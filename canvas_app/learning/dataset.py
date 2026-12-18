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

from canvas_app.common.vocabulary import ALL_CLASSES, CLASS_TO_INDEX, NON_COMMAND
from canvas_app.learning.augment import augment
from canvas_app.learning.features import DEFAULT_ASPECT, LIVE_MIN_FRAMES, LIVE_WINDOW_S, make_features

# Gestures that are a held pose: every live-length window of the clip shows the gesture.
# For motion gestures only windows holding most of the movement are used as crops.
STATIC_LABELS = ("point", "peace", "fist", NON_COMMAND)
CROP_STRIDE_S = 0.15
CROP_ENERGY_FRACTION = 0.6


@dataclass
class RawClip:
    """The recording itself (kept so the live recogniser can be replayed over it)."""
    landmarks: np.ndarray    # (N, 21, 2) normalised image coords, NaN rows = hand lost
    timestamps: np.ndarray   # (N,) seconds
    handedness: str
    label: str
    aspect: float


@dataclass
class Clip:
    features: np.ndarray   # (T, 21, 5)
    label: int
    user: str
    handedness: str
    path: str
    crop: bool = False                 # a live-length window cut from a longer recording
    raw: Optional[RawClip] = None      # only on whole clips, when load_clips(keep_raw=True)


def motion_energy(landmarks: np.ndarray) -> np.ndarray:
    """Per-frame movement of wrist + index tip + middle tip (0 for the first frame and lost frames)."""
    p = np.nan_to_num(np.asarray(landmarks, np.float64)[:, [0, 8, 12], :2])
    return np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=2).sum(1)]


def window_crops(raw: RawClip, user: str, path: str, win: float = LIVE_WINDOW_S,
                 stride: float = CROP_STRIDE_S, min_frames: int = LIVE_MIN_FRAMES,
                 energy_fraction: float = CROP_ENERGY_FRACTION) -> List[Clip]:
    """Live-length windows of one recording, as the live recogniser will see the gesture.

    Recordings are 1.2-2.0 s; the live recogniser looks at the last 1.0 s. Training only on whole
    clips made swipes look different live (measured: swipe_down 0/8 fired in replay). Motion gestures
    keep windows holding >= energy_fraction of the clip's movement; held poses and none keep all.
    """
    ts, lm = raw.timestamps, raw.landmarks
    if len(ts) < min_frames:
        return []
    e = motion_energy(lm)
    total = e.sum()
    static = raw.label in STATIC_LABELS
    out: List[Clip] = []
    t = ts[0]
    while t + win <= ts[-1] + 1e-6:
        m = (ts >= t) & (ts <= t + win)
        if m.sum() >= min_frames and (static or total <= 0 or e[m].sum() >= energy_fraction * total):
            f = make_features(lm[m], raw.handedness, raw.aspect)
            if f is not None:
                out.append(Clip(f, CLASS_TO_INDEX[raw.label], user, raw.handedness,
                                f"{path}@{t - ts[0]:.2f}", crop=True))
        t += stride
    return out


def save_clip(path: Path, landmarks: np.ndarray, timestamps: np.ndarray, handedness: str,
              label: str, user: str, aspect: float = DEFAULT_ASPECT) -> None:
    if label not in CLASS_TO_INDEX:
        raise ValueError(f"Unknown label {label!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, landmarks=np.asarray(landmarks, np.float32),
                        timestamps=np.asarray(timestamps, np.float64), handedness=handedness,
                        label=label, user=user, aspect=float(aspect))


def load_clips(root: Path, crops: bool = False, keep_raw: bool = False) -> Tuple[List[Clip], List[str]]:
    """Load every clip under root. Returns (clips, list of skipped-file reasons).

    crops: also add live-length windows of each recording (Clip.crop = True), after the whole clip.
    keep_raw: keep the raw landmarks on the whole clips (Clip.raw) for live-style replay scoring.
    """
    clips: List[Clip] = []
    skipped: List[str] = []
    for f in sorted(Path(root).rglob("*.npz")):
        try:
            z = np.load(f, allow_pickle=False)
            label = str(z["label"])
            if label not in CLASS_TO_INDEX:
                skipped.append(f"{f}: unknown label {label}")
                continue
            hand, aspect, user = str(z["handedness"]), float(z["aspect"]), str(z["user"])
            feats = make_features(z["landmarks"], hand, aspect)
            if feats is None:
                skipped.append(f"{f}: hand missing in too many frames")
                continue
            raw = None
            if crops or keep_raw:
                raw = RawClip(np.asarray(z["landmarks"], np.float64)[..., :2],
                              np.asarray(z["timestamps"], np.float64), hand, label, aspect)
            clips.append(Clip(feats, CLASS_TO_INDEX[label], user, hand, str(f),
                              raw=raw if keep_raw else None))
            if crops and raw is not None:
                clips.extend(window_crops(raw, user, str(f)))
        except Exception as exc:  # noqa: BLE001 - report and keep going
            skipped.append(f"{f}: {exc}")
    return clips, skipped


def summary(clips: Sequence[Clip]) -> str:
    users = sorted({c.user for c in clips})
    whole = [c for c in clips if not c.crop]
    n_crop = len(clips) - len(whole)
    lines = [f"{len(whole)} clips from {len(users)} users: {', '.join(users)}"
             + (f"  (+ {n_crop} live-length crops)" if n_crop else "")]
    for i, name in enumerate(ALL_CLASSES):
        n = sum(c.label == i for c in whole)
        left = sum(c.label == i and c.handedness.lower().startswith("l") for c in whole)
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
        x = augment(c.features, self.rng, c.label) if self.train else c.features
        return torch.from_numpy(np.ascontiguousarray(x)), c.label


def class_weights(clips: Sequence[Clip], num_classes: int) -> "torch.Tensor":
    """Inverse-frequency weights so rare gestures are not ignored (none is usually the largest)."""
    counts = np.bincount([c.label for c in clips], minlength=num_classes).astype(np.float64)
    present = counts > 0
    w = np.zeros(num_classes)
    w[present] = counts.sum() / (present.sum() * counts[present])
    # Absent classes (Jester has 3 of our 9) get weight 0: label smoothing applies the class weights to
    # every class, so a large weight on an absent class made the model predict it (Jester val acc ~0).
    return torch.tensor(w / w[present].mean(), dtype=torch.float32)
