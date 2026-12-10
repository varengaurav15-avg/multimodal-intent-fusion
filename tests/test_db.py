"""SQLite store: profiles, Face ID embeddings, events, trials, migration and file fallback."""
import json
import threading

import numpy as np

from canvas_app.core.db import SCHEMA_VERSION, Database, open_db
from canvas_app.core.profiles import ProfileStore
from canvas_app.eventlog.logger import EventLog


def test_profiles_and_faces_roundtrip(tmp_path):
    db = Database(tmp_path / "app.db")
    assert db.query("PRAGMA user_version")[0]["user_version"] == SCHEMA_VERSION
    assert db.query("PRAGMA journal_mode")[0]["journal_mode"] == "wal"
    db.upsert_profile({"id": "gaurav", "name": "Gaurav", "role": "operator", "created": "2026-12-09 10:00:00"})
    emb = np.random.default_rng(0).normal(0, 1, (20, 512)).astype(np.float32)
    db.set_face("gaurav", emb)
    assert np.array_equal(db.faces()["gaurav"], emb)                 # bit-exact: Face ID unchanged
    db.upsert_profile({"id": "gaurav", "name": "Gaurav", "role": "operator", "created": "x", "last_seen": "now"})
    assert db.profiles()[0]["last_seen"] == "now" and db.profiles()[0]["created"] == "2026-12-09 10:00:00"
    db.delete_profile("gaurav")
    assert db.profiles() == [] and db.faces() == {}                  # face row deleted with the profile
    db.close()


def test_events_from_many_threads_all_arrive(tmp_path):
    db = Database(tmp_path / "app.db")
    db.start_session("s1")

    def worker(k):
        for i in range(200):
            db.log_event("s1", float(i), "w", "decision" if i % 2 else "action", {"k": k, "i": i, "v": np.float32(0.5)})
    threads = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    db.end_session("s1")
    assert db.query("SELECT events FROM sessions WHERE id='s1'")[0]["events"] == 800
    row = db.query("SELECT payload FROM events WHERE type='decision' LIMIT 1")[0]
    assert json.loads(row["payload"])["v"] == 0.5
    db.close()


def test_eventlog_writes_database_and_jsonl(tmp_path):
    db = Database(tmp_path / "app.db")
    ev = EventLog(tmp_path / "logs", session="t1", db=db)
    ev.log("decision", outcome="execute", scores=np.array([0.7, 0.2]))
    ev.log("action", command="inspect", target="blade_7")
    ev.close()
    lines = (tmp_path / "logs" / "session_t1.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    rows = db.query("SELECT type, payload FROM events WHERE session_id='t1' ORDER BY id")
    assert [r["type"] for r in rows] == ["decision", "action"]
    assert json.loads(rows[0]["payload"])["scores"] == [0.7, 0.2]
    db.close()


def test_trials_table(tmp_path):
    db = Database(tmp_path / "app.db")
    rec = {"index": 3, "condition": "conflict", "spacing": 0.09, "noise": "quiet", "goal": "t2",
           "kind": "clarify", "outcome": "correct_clarify", "result": {"decision": {"kind": "clarify"}}}
    db.add_trial("P01_x", "P01", rec)
    r = db.query("SELECT * FROM trials")[0]
    assert (r["idx"], r["condition"], r["spacing"], r["outcome"]) == (3, "conflict", 0.09, "correct_clarify")
    db.close()


def test_profile_store_imports_old_folders_once(tmp_path):
    root = tmp_path / "profiles"
    (root / "gaurav").mkdir(parents=True)
    (root / "gaurav" / "profile.json").write_text(json.dumps(
        {"id": "gaurav", "name": "Gaurav", "role": "operator", "created": "2026-12-09 10:00:00",
         "last_seen": "", "certified_level": 2}), encoding="utf-8")
    emb = np.random.default_rng(1).normal(0, 1, (20, 512)).astype(np.float32)
    np.save(root / "gaurav" / "face.npy", emb)
    store = ProfileStore(root)
    assert store.db is not None and store.db.path == tmp_path / "app.db"
    assert store.profiles["gaurav"].role == "operator" and np.array_equal(store.faces["gaurav"], emb)
    p = store.create("Pavan K", "technician")
    store.set_face(p.id, emb[:4])
    again = ProfileStore(root)                                      # restart: same people, same faces
    assert set(again.profiles) == {"gaurav", "pavan-k"} and again.faces["pavan-k"].shape == (4, 512)
    again.delete("gaurav")
    assert not (root / "gaurav").exists()
    assert set(ProfileStore(root).profiles) == {"pavan-k"}          # deleted person not re-imported


def test_profile_store_falls_back_to_files(tmp_path):
    root = tmp_path / "profiles"
    store = ProfileStore(root)
    store.db.conn.close()                                           # database broken mid-session
    p = store.create("Guest Judge", "technician")
    store.set_face(p.id, np.ones((4, 512), np.float32))
    assert store.db is None and (root / p.id / "profile.json").is_file() and (root / p.id / "face.npy").is_file()
    files_only = ProfileStore(root, use_db=False)
    assert p.id in files_only.profiles and p.id in files_only.faces


def test_open_db_is_shared(tmp_path):
    assert open_db(tmp_path / "a.db") is open_db(tmp_path / "a.db")
