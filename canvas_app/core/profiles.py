"""User profiles: face fingerprints, gaze calibration and gesture enrollment per person.

data/profiles/<user_id>/
    profile.json        name, role, created, last_seen
    face.npy            (N, 512) enrolled face embeddings
    gaze.json           gaze calibration (perception/gaze.py)
    gesture_protos.npz  gesture enrollment prototypes (learning/enrollment.py)
Stored only on this laptop. Delete the folder to remove a person completely.
"""
from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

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
    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = Path(root or PROFILE_DIR)
        self.root.mkdir(parents=True, exist_ok=True)
        self.profiles: Dict[str, Profile] = {}
        self.faces: Dict[str, np.ndarray] = {}
        self.reload()

    def reload(self) -> None:
        self.profiles.clear()
        self.faces.clear()
        for d in sorted(self.root.iterdir()):
            pj = d / "profile.json"
            if not pj.is_file():
                continue
            try:
                p = Profile(**json.loads(pj.read_text(encoding="utf-8")))
            except Exception:  # noqa: BLE001 - skip a broken profile
                continue
            self.profiles[p.id] = p
            fn = d / "face.npy"
            if fn.is_file():
                self.faces[p.id] = np.load(fn)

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
        d.mkdir(parents=True, exist_ok=True)
        (d / "profile.json").write_text(json.dumps(asdict(p), indent=2), encoding="utf-8")
        self.profiles[p.id] = p

    def set_face(self, user_id: str, embeddings: np.ndarray) -> None:
        np.save(self._dir(user_id) / "face.npy", embeddings.astype(np.float32))
        self.faces[user_id] = embeddings.astype(np.float32)

    def touch(self, user_id: str) -> None:
        p = self.profiles.get(user_id)
        if p:
            p.last_seen = time.strftime("%Y-%m-%d %H:%M:%S")
            self.save(p)

    def path(self, user_id: str, name: str) -> Path:
        return self._dir(user_id) / name

    def delete(self, user_id: str) -> None:
        d = self._dir(user_id)
        if d.is_dir():
            shutil.rmtree(d)
        self.profiles.pop(user_id, None)
        self.faces.pop(user_id, None)

    def list(self) -> List[Dict[str, object]]:
        return [asdict(p) | {"has_face": p.id in self.faces,
                             "has_gaze": self.path(p.id, "gaze.json").is_file(),
                             "has_gestures": self.path(p.id, "gesture_protos.npz").is_file()}
                for p in self.profiles.values()]
