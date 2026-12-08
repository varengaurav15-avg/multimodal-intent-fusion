"""Recorded gesture clips on disk, and loading them for training.

Folder layout (one file per clip):
    data/clips/<user>/<label>/<anything>.npz

Each .npz holds:
    landmarks  float32 (N, 21, 3)  normalised image coords from the Hand Landmarker; NaN rows
                                   where the hand was not found
    timestamps float64 (N,)        perf_counter seconds of each frame
    handedness str                 "Right" or "Left" (the user's own hand)
    label      str                 one of vocabulary.ALL_CLASSES
    user       str                 participant id, e.g. "P03"
    aspect     float               frame width / height (640/480 for the default camera)

Keeping the raw landmarks (not features) means feature changes never need re-recording.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:                       # torch is only needed for training; the live runtime imports save_clip
    import torch
    from torch.utils.data import Dataset
except ImportError:        # pragma: no cover
    torch = None
    Dataset = object

from canvas_app.common.vocabulary import ALL_CLASSES, CLASS_TO_INDEX
from canvas_app.learning.augment import augment
from canvas_app.learning.features import DEFAULT_ASPECT, make_features


@dataclass
class Clip:
    features: np.ndarray   # (T, 21, 5)
    label: int
    user: str
    handedness: str
    path: str


def save_clip(path: Path, landmarks: np.ndarray, timestamps: np.ndarray, handedness: str,
              label: str, user: str, aspect: float = DEFAULT_ASPECT) -> None:
    if label not in CLASS_TO_INDEX:
        raise ValueError(f"Unknown label {label!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, landmarks=np.asarray(landmarks, np.float32),
                        timestamps=np.asarray(timestamps, np.float64), handedness=handedness,
                        label=label, user=user, aspect=float(aspect))


def load_clips(root: Path) -> Tuple[List[Clip], List[str]]:
    """Load every clip under root. Returns (clips, list of skipped-file reasons)."""
    clips: List[Clip] = []
    skipped: List[str] = []
    for f in sorted(Path(root).rglob("*.npz")):
        try:
            z = np.load(f, allow_pickle=False)
            label = str(z["label"])
            if label not in CLASS_TO_INDEX:
                skipped.append(f"{f}: unknown label {label}")
                continue
            feats = make_features(z["landmarks"], str(z["handedness"]), float(z["aspect"]))
            if feats is None:
                skipped.append(f"{f}: hand missing in too many frames")
                continue
            clips.append(Clip(feats, CLASS_TO_INDEX[label], str(z["user"]), str(z["handedness"]), str(f)))
        except Exception as exc:  # noqa: BLE001 - report and keep going
            skipped.append(f"{f}: {exc}")
    return clips, skipped


def summary(clips: Sequence[Clip]) -> str:
    users = sorted({c.user for c in clips})
    lines = [f"{len(clips)} clips from {len(users)} users: {', '.join(users)}"]
    for i, name in enumerate(ALL_CLASSES):
        n = sum(c.label == i for c in clips)
        left = sum(c.label == i and c.handedness.lower().startswith("l") for c in clips)
        lines.append(f"  {name:<11} {n:5d}  (left hand {left})")
    return "\n".join(lines)


class ClipDataset(Dataset):
    def __init__(self, clips: Sequence[Clip], train: bool, seed: int = 0) -> None:
        self.clips = list(clips)
        self.train = train
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, i: int):
        c = self.clips[i]
        x = augment(c.features, self.rng) if self.train else c.features
        return torch.from_numpy(np.ascontiguousarray(x)), c.label


def class_weights(clips: Sequence[Clip], num_classes: int) -> "torch.Tensor":
    """Inverse-frequency weights so rare gestures are not ignored (none is usually the largest)."""
    counts = np.bincount([c.label for c in clips], minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    w = counts.sum() / (num_classes * counts)
    return torch.tensor(w / w.mean(), dtype=torch.float32)
