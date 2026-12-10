"""User profiles: face fingerprints, gaze calibration and gesture enrollment per person.

data/app.db (core/db.py)   profiles (name, role, created, last_seen) + faces ((N, 512) embeddings)
data/profiles/<user_id>/
    gaze.json           gaze calibration (perception/gaze.py)
    gesture_protos.npz  gesture enrollment prototypes (learning/enrollment.py)
Older installs kept profile.json + face.npy in the folder: they are imported into the database
once, automatically. If the database cannot be opened, profiles are read/written as those files.
Stored only on this laptop. Deleting a profile removes its database rows and its folder.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

log = logging.getLogger("profiles")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROFILE_DIR = PROJECT_ROOT / "data" / "profiles"
ROLES = ("operator", "technician", "guest")


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return s or f"user-{int(time.time())}"


@dataclass
class Profile:
    id: str
    name: str
    role: str = "technician"
    created: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))
    last_seen: str = ""
    certified_level: int = 2

    @property
    def dir(self) -> Path:
        return PROFILE_DIR / self.id

    @property
    def can_sign_off(self) -> bool:
        return self.role in ("operator", "technician")


class ProfileStore:
    def __init__(self, root: Optional[Path] = None, use_db: bool = True) -> None:
        from canvas_app.core.db import open_db
        self.root = Path(root or PROFILE_DIR)
        self.root.mkdir(parents=True, exist_ok=True)
        self.profiles: Dict[str, Profile] = {}
        self.anchors: Dict[str, np.ndarray] = {}     # enrolment samples (never changed by adaptation)
        self.adaptive: Dict[str, np.ndarray] = {}    # recent samples (security/face_id.py: FaceAdapter)
        self.faces: Dict[str, np.ndarray] = {}       # anchors + adaptive: what identification compares with
        # data/profiles -> data/app.db (tests with a temp root get their own temp database)
        self.db = open_db(self.root.parent / "app.db") if use_db else None
        try:
            if self.db is not None:
                self._import_files()
            self.reload()
        except sqlite3.Error:
            log.exception("profile database unreadable: using the profile folders")
            self.db = None
            self.reload()

    def _db_or_files(self, db_write, file_write) -> None:
        """Write to the database; if that fails, keep working with the folder files."""
        if self.db is not None:
            try:
                db_write()
                return
            except sqlite3.Error:
                log.exception("profile database write failed: switching to the profile folders")
                self.db = None
        file_write()

    def _file_profiles(self):
        for d in sorted(self.root.iterdir()):
            pj = d / "profile.json"
            if not pj.is_file():
                continue
            try:
                p = Profile(**json.loads(pj.read_text(encoding="utf-8")))
            except Exception:  # noqa: BLE001 - skip a broken profile
                continue
            fn = d / "face.npy"
            yield p, (np.load(fn) if fn.is_file() else None)

    def _import_files(self) -> None:
        """One-time move of folder profiles (profile.json + face.npy) into the database."""
        known = {r["id"] for r in self.db.profiles()}
        for p, face in self._file_profiles():
            if p.id in known:
                continue
            self.db.upsert_profile(asdict(p))
            if face is not None:
                self.db.set_face(p.id, face)

    def reload(self) -> None:
        self.profiles.clear()
        self.anchors.clear()
        self.adaptive.clear()
        if self.db is not None:
            fields = set(Profile.__dataclass_fields__)
            for row in self.db.profiles():
                p = Profile(**{k: v for k, v in row.items() if k in fields})
                self.profiles[p.id] = p
            self.anchors.update({k: v for k, v in self.db.faces().items() if k in self.profiles})
            self.adaptive.update({k: v for k, v in self.db.face_updates().items() if k in self.anchors})
        else:
            for p, face in self._file_profiles():
                self.profiles[p.id] = p
                if face is not None:
                    self.anchors[p.id] = face
                fa = self._dir(p.id) / "face_adaptive.npy"
                if face is not None and fa.is_file():
                    self.adaptive[p.id] = np.load(fa)
        self._combine()

    def _combine(self) -> None:
        self.faces.clear()
        for uid, a in self.anchors.items():
            extra = self.adaptive.get(uid)
            self.faces[uid] = np.concatenate([a, extra]) if extra is not None and len(extra) else a

    def add_face_sample(self, user_id: str, embedding: np.ndarray, score: float, keep: int = 10) -> None:
        """Slow adaptation: one recent face sample (oldest dropped beyond `keep`)."""
        e = np.asarray(embedding, np.float32).reshape(1, -1)
        prev = self.adaptive.get(user_id, np.zeros((0, e.shape[1]), np.float32))
        new = np.concatenate([prev, e])[-keep:]
        self._db_or_files(lambda: self.db.add_face_update(user_id, e, score, keep),
                          lambda: np.save(self._dir(user_id) / "face_adaptive.npy", new))
        self.adaptive[user_id] = new
        self._combine()

    def _dir(self, user_id: str) -> Path:
        return self.root / user_id

    def create(self, name: str, role: str = "technician") -> Profile:
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        base = slug(name)
        uid, n = base, 2
        while uid in self.profiles:
            uid, n = f"{base}-{n}", n + 1
        p = Profile(uid, name.strip() or uid, role)
        self.save(p)
        return p

    def save(self, p: Profile) -> None:
        d = self._dir(p.id)
        d.mkdir(parents=True, exist_ok=True)            # gaze / gesture files live here
        self._db_or_files(lambda: self.db.upsert_profile(asdict(p)),
                          lambda: (d / "profile.json").write_text(json.dumps(asdict(p), indent=2), encoding="utf-8"))
        self.profiles[p.id] = p

    def set_face(self, user_id: str, embeddings: np.ndarray) -> None:
        """(Re-)enrolment: new anchors; earlier adapted samples are dropped."""
        e = embeddings.astype(np.float32)
        d = self._dir(user_id)
        d.mkdir(parents=True, exist_ok=True)

        def db_write():
            self.db.set_face(user_id, e)
            self.db.clear_face_updates(user_id)

        def file_write():
            np.save(d / "face.npy", e)
            (d / "face_adaptive.npy").unlink(missing_ok=True)
        self._db_or_files(db_write, file_write)
        self.anchors[user_id] = e
        self.adaptive.pop(user_id, None)
        self._combine()

    def touch(self, user_id: str) -> None:
        p = self.profiles.get(user_id)
        if p:
            p.last_seen = time.strftime("%Y-%m-%d %H:%M:%S")
            self.save(p)

    def path(self, user_id: str, name: str) -> Path:
        return self._dir(user_id) / name

    def delete(self, user_id: str) -> None:
        self._db_or_files(lambda: self.db.delete_profile(user_id), lambda: None)
        d = self._dir(user_id)
        if d.is_dir():
            shutil.rmtree(d)
        self.profiles.pop(user_id, None)
        self.anchors.pop(user_id, None)
        self.adaptive.pop(user_id, None)
        self.faces.pop(user_id, None)

    def list(self) -> List[Dict[str, object]]:
        return [asdict(p) | {"has_face": p.id in self.faces,
                             "face_samples_adapted": int(len(self.adaptive.get(p.id, ()))),
                             "has_gaze": self.path(p.id, "gaze.json").is_file(),
                             "has_gestures": self.path(p.id, "gesture_protos.npz").is_file()}
                for p in self.profiles.values()]
