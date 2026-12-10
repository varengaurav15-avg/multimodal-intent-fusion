"""The app's database: one SQLite file, data/app.db (git-ignored, stays on this laptop).

Why SQLite: it is built into Python (nothing to install or keep running on demo day), one file,
crash-safe (WAL journal), and fast enough for far more than one laptop needs.

What lives here
    profiles      who is enrolled (name, role, created, last seen)
    faces         their Face ID enrolment embeddings (float32 blobs, never photos)
    face_updates  up to 10 recent samples per person (slow adaptation: beard, haircut)
    sessions   one row per server run
    events     every logged event (decisions with the full equation, transcripts, actions, ...)
    trials     conflict-trial results (one row per trial, with the logged decision)
What stays as files (read directly by training/calibration code; moving them gains nothing):
    data/clips/...                 gesture recordings (landmarks only)
    data/profiles/<id>/gaze.json, gesture_protos.npz
    models/...                     trained models
    logs/session_*.jsonl           plain-text copy of the events (backup; never lost if the db is)

Events are written by a background thread in small batches, so the camera/decision loops never
wait for the disk. If the database cannot be opened, callers fall back to files (demo never breaks).

Quick look from a console:
    .venv\\Scripts\\python -m canvas_app.core.db              # tables, row counts, last session
"""
from __future__ import annotations

import json
import logging
import queue
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

log = logging.getLogger("db")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "app.db"
SCHEMA_VERSION = 2          # 2: face_updates (Face ID slow adaptation)

SCHEMA = """
CREATE TABLE IF NOT EXISTS profiles (
    id              TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    role            TEXT NOT NULL,
    created         TEXT NOT NULL,
    last_seen       TEXT NOT NULL DEFAULT '',
    certified_level INTEGER NOT NULL DEFAULT 2
) STRICT;
CREATE TABLE IF NOT EXISTS faces (
    user_id    TEXT PRIMARY KEY REFERENCES profiles(id) ON DELETE CASCADE,
    n          INTEGER NOT NULL,
    dim        INTEGER NOT NULL,
    embeddings BLOB NOT NULL,
    updated    TEXT NOT NULL
) STRICT;
CREATE TABLE IF NOT EXISTS sessions (
    id      TEXT PRIMARY KEY,
    started TEXT NOT NULL,
    ended   TEXT,
    events  INTEGER NOT NULL DEFAULT 0
) STRICT;
CREATE TABLE IF NOT EXISTS events (
    id         INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL,
    t          REAL NOT NULL,
    wall       TEXT NOT NULL,
    type       TEXT NOT NULL,
    payload    TEXT NOT NULL
) STRICT;
CREATE INDEX IF NOT EXISTS events_by_session ON events(session_id, type);
CREATE INDEX IF NOT EXISTS events_by_type ON events(type, wall);
CREATE TABLE IF NOT EXISTS trials (
    id          INTEGER PRIMARY KEY,
    run         TEXT NOT NULL,
    participant TEXT NOT NULL,
    idx         INTEGER NOT NULL,
    condition   TEXT,
    spacing     REAL,
    noise       TEXT,
    outcome     TEXT,
    payload     TEXT NOT NULL,
    wall        TEXT NOT NULL
) STRICT;
CREATE INDEX IF NOT EXISTS trials_by_run ON trials(run, idx);
CREATE TABLE IF NOT EXISTS face_updates (
    id        INTEGER PRIMARY KEY,
    user_id   TEXT NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
    embedding BLOB NOT NULL,
    score     REAL NOT NULL,
    added     TEXT NOT NULL
) STRICT;
"""


def _jsonable(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (set, tuple)):
        return list(o)
    if hasattr(o, "__dict__"):
        return o.__dict__
    return str(o)


def dumps(o: Any) -> str:
    return json.dumps(o, default=_jsonable, ensure_ascii=False)


class Database:
    def __init__(self, path: Path = DB_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        # autocommit mode; explicit transactions where several statements belong together
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=5.0, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        for pragma in ("journal_mode=WAL", "synchronous=NORMAL", "foreign_keys=ON", "busy_timeout=5000"):
            self.conn.execute(f"PRAGMA {pragma}")
        self._migrate()
        self._queue: "queue.Queue[Optional[Tuple]]" = queue.Queue(maxsize=20000)
        self._writer: Optional[threading.Thread] = None
        self._closed = False

    # ------------------------------------------------------------------ schema
    def _migrate(self) -> None:
        with self._lock:
            version = self.conn.execute("PRAGMA user_version").fetchone()[0]
            if version < SCHEMA_VERSION:
                self.conn.executescript(SCHEMA)
                self.conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def execute(self, sql: str, args: Iterable[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            return self.conn.execute(sql, tuple(args))

    def query(self, sql: str, args: Iterable[Any] = ()) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, tuple(args)).fetchall()]

    # ------------------------------------------------------------------ profiles + faces
    def upsert_profile(self, p: Dict[str, Any]) -> None:
        self.execute("""INSERT INTO profiles (id, name, role, created, last_seen, certified_level)
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(id) DO UPDATE SET name=excluded.name, role=excluded.role,
                          last_seen=excluded.last_seen, certified_level=excluded.certified_level""", (
            p["id"], p["name"], p["role"], p["created"], p.get("last_seen", ""), int(p.get("certified_level", 2))))

    def profiles(self) -> List[Dict[str, Any]]:
        return self.query("SELECT * FROM profiles ORDER BY created, id")

    def set_face(self, user_id: str, embeddings: np.ndarray) -> None:
        e = np.ascontiguousarray(embeddings, dtype=np.float32)
        if e.ndim != 2:
            raise ValueError("face embeddings must be (N, D)")
        self.execute("""INSERT INTO faces (user_id, n, dim, embeddings, updated) VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(user_id) DO UPDATE SET n=excluded.n, dim=excluded.dim,
                          embeddings=excluded.embeddings, updated=excluded.updated""",
                     (user_id, e.shape[0], e.shape[1], e.tobytes(), time.strftime("%Y-%m-%d %H:%M:%S")))

    def faces(self) -> Dict[str, np.ndarray]:
        out = {}
        for r in self.query("SELECT user_id, n, dim, embeddings FROM faces"):
            out[r["user_id"]] = np.frombuffer(r["embeddings"], dtype=np.float32).reshape(r["n"], r["dim"]).copy()
        return out

    def add_face_update(self, user_id: str, embedding: np.ndarray, score: float, keep: int) -> None:
        """One adapted face sample; only the newest `keep` per person are kept."""
        e = np.ascontiguousarray(embedding, dtype=np.float32).reshape(-1)
        with self._lock:
            self.conn.execute("BEGIN")
            try:
                self.conn.execute("INSERT INTO face_updates (user_id, embedding, score, added) VALUES (?, ?, ?, ?)",
                                  (user_id, e.tobytes(), float(score), time.strftime("%Y-%m-%d %H:%M:%S")))
                self.conn.execute("""DELETE FROM face_updates WHERE user_id = ? AND id NOT IN
                                     (SELECT id FROM face_updates WHERE user_id = ? ORDER BY id DESC LIMIT ?)""",
                                  (user_id, user_id, keep))
                self.conn.execute("COMMIT")
            except sqlite3.Error:
                self.conn.execute("ROLLBACK")
                raise

    def face_updates(self) -> Dict[str, np.ndarray]:
        out: Dict[str, List[np.ndarray]] = {}
        for r in self.query("SELECT user_id, embedding FROM face_updates ORDER BY id"):
            out.setdefault(r["user_id"], []).append(np.frombuffer(r["embedding"], dtype=np.float32).copy())
        return {k: np.stack(v) for k, v in out.items()}

    def clear_face_updates(self, user_id: str) -> None:
        self.execute("DELETE FROM face_updates WHERE user_id = ?", (user_id,))

    def delete_profile(self, user_id: str) -> None:
        self.execute("DELETE FROM profiles WHERE id = ?", (user_id,))     # face row goes with it (cascade)

    # ------------------------------------------------------------------ sessions + events
    def start_session(self, session_id: str) -> None:
        self.execute("INSERT OR IGNORE INTO sessions (id, started) VALUES (?, ?)",
                     (session_id, time.strftime("%Y-%m-%d %H:%M:%S")))
        self._start_writer()

    def end_session(self, session_id: str) -> None:
        self.flush()
        self.execute("""UPDATE sessions SET ended = ?, events = (SELECT COUNT(*) FROM events WHERE session_id = ?)
                        WHERE id = ?""", (time.strftime("%Y-%m-%d %H:%M:%S"), session_id, session_id))

    def log_event(self, session_id: str, t: float, wall: str, type_: str, payload: Any) -> None:
        """Queue one event (payload: dict or JSON text); written by the background writer
        within ~0.5 s. Never blocks."""
        if self._closed:
            return
        self._start_writer()
        text = payload if isinstance(payload, str) else dumps(payload)
        try:
            self._queue.put_nowait(("event", (session_id, t, wall, type_, text)))
        except queue.Full:
            log.warning("event queue full: event %s kept only in the jsonl log", type_)

    def add_trial(self, run: str, participant: str, rec: Dict[str, Any]) -> None:
        """One conflict trial (trials/runner.py record: Trial fields + kind/outcome/latency/result)."""
        sp = rec.get("spacing")
        self.execute("""INSERT INTO trials (run, participant, idx, condition, spacing, noise, outcome, payload, wall)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                     (run, participant, int(rec.get("index", -1)), rec.get("condition"),
                      None if sp is None else float(sp), rec.get("noise"), rec.get("outcome"), dumps(rec),
                      time.strftime("%Y-%m-%d %H:%M:%S")))

    def _start_writer(self) -> None:
        with self._lock:
            if self._writer is None or not self._writer.is_alive():
                self._writer = threading.Thread(target=self._write_loop, name="db-writer", daemon=True)
                self._writer.start()

    def _write_loop(self) -> None:
        while True:
            item = self._queue.get()
            batch = [item]
            deadline = time.monotonic() + 0.5
            while item is not None and len(batch) < 500:
                try:
                    item = self._queue.get(timeout=max(0.0, deadline - time.monotonic()))
                    batch.append(item)
                except queue.Empty:
                    break
            rows = [b[1] for b in batch if b is not None and b[0] == "event"]
            flushes = [b[1] for b in batch if b is not None and b[0] == "flush"]
            if rows:
                try:
                    with self._lock:
                        self.conn.execute("BEGIN")
                        self.conn.executemany("INSERT INTO events (session_id, t, wall, type, payload) "
                                              "VALUES (?, ?, ?, ?, ?)", rows)
                        self.conn.execute("COMMIT")
                except sqlite3.Error:
                    log.exception("could not write %d events (they are still in the jsonl log)", len(rows))
                    try:
                        with self._lock:
                            self.conn.execute("ROLLBACK")
                    except sqlite3.Error:
                        pass
            for ev in flushes:
                ev.set()
            if any(b is None for b in batch):
                return

    def flush(self, timeout: float = 5.0) -> None:
        """Wait until every queued event is in the database."""
        if self._writer is None or not self._writer.is_alive():
            return
        done = threading.Event()
        self._queue.put(("flush", done))
        done.wait(timeout)

    def close(self) -> None:
        if self._closed:
            return
        self.flush()
        self._closed = True
        if self._writer is not None and self._writer.is_alive():
            self._queue.put(None)
            self._writer.join(timeout=5.0)
        with self._lock:
            self.conn.close()


_open: Dict[Path, Database] = {}
_open_lock = threading.Lock()


def open_db(path: Optional[Path] = None) -> Optional[Database]:
    """Shared Database for a path (one connection per file per process), or None if it can't open."""
    p = Path(path or DB_PATH).resolve()
    with _open_lock:
        db = _open.get(p)
        if db is not None and not db._closed:                 # noqa: SLF001
            return db
        try:
            db = Database(p)
        except (sqlite3.Error, OSError):
            log.exception("database %s unavailable: using files only", p)
            return None
        _open[p] = db
        return db


def main() -> None:
    db = open_db()
    if db is None:
        raise SystemExit(f"Could not open {DB_PATH}")
    print(f"{db.path}  (SQLite {sqlite3.sqlite_version})")
    for t in ("profiles", "faces", "face_updates", "sessions", "events", "trials"):
        print(f"  {t:<9} {db.query(f'SELECT COUNT(*) AS n FROM {t}')[0]['n']:>8} rows")
    last = db.query("SELECT * FROM sessions ORDER BY started DESC LIMIT 1")
    if last:
        s = last[0]
        print(f"  last session {s['id']}  started {s['started']}  ended {s['ended'] or '(running)'}")
        for r in db.query("SELECT type, COUNT(*) AS n FROM events WHERE session_id = ? GROUP BY type "
                          "ORDER BY n DESC LIMIT 12", (s["id"],)):
            print(f"      {r['type']:<22}{r['n']:>6}")


if __name__ == "__main__":
    main()
