"""Training-time augmentation for (T, 21, 5) gesture clips.

What it varies, and why:
  rotation ±15°     people hold their hand at slightly different angles
  scale 0.85-1.15   hand size / distance estimate is never exact
  stretch x/y ±10%  camera aspect and hand proportions differ between people
  time warp         people perform the same gesture at different speeds
  jitter            MediaPipe landmarks wobble frame to frame
  frame drop        tracking briefly fails
  finger lengths    every hand has its own proportions (each finger ±12% from its knuckle)
  foreshortening    a hand tilted towards or away from the camera looks shorter along one axis
  wander            (pose gestures only: point, peace, fist, pinch_drag) the hand drifts along a
                    smooth, never circular path. Strangers aim while pointing: IPN Hand's people
                    move the fingertip ~3.4 hand lengths while pointing, and a model that only saw
                    still points read that as a loop (16 Dec). A pose gesture is defined by its
                    shape, so moving it keeps the label.

What it never does: mirror left/right. A mirrored swipe_left becomes a rightward swipe,
which would teach the model the wrong label. The handedness channel (4) is left untouched.
"""
from __future__ import annotations

import numpy as np

from typing import Optional, Union

from canvas_app.common.vocabulary import ALL_CLASSES
from canvas_app.learning.features import T_FRAMES

POSE_CLASSES = ("point", "peace", "fist", "pinch_drag")
FINGERS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
WANDER_P = 0.5            # share of pose clips that get a drifting path
WANDER_MAX = 3.5          # hand lengths (IPN pointing: median 3.4)
FINGER_JITTER = 0.12
FORESHORTEN_MIN = 0.75
STRANGER = True           # finger lengths, foreshortening, wander (train --aug-basic turns them off)


def _rotate_scale(xy: np.ndarray, angle: float, scale: float, sx: float, sy: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    out = xy @ rot.T * scale
    out[..., 0] *= sx
    out[..., 1] *= sy
    return out


def time_warp(clip: np.ndarray, rng: np.random.Generator, strength: float = 0.25) -> np.ndarray:
    """Resample along time with a smooth random speed curve (start and end kept)."""
    t = clip.shape[0]
    knots = 1.0 + rng.uniform(-strength, strength, size=4)
    speed = np.interp(np.linspace(0, 3, t), np.arange(4), knots)
    pos = np.cumsum(speed)
    pos = (pos - pos[0]) / (pos[-1] - pos[0]) * (t - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    w = (pos - lo)[:, None, None]
    return ((1 - w) * clip[lo] + w * clip[hi]).astype(np.float32)


def finger_lengths(clip: np.ndarray, rng: np.random.Generator, amount: float = FINGER_JITTER) -> np.ndarray:
    """Stretch each finger from its knuckle by its own factor (shape and path stay consistent)."""
    out = clip.copy()
    offset = out[:, 0:1, 2:4] - out[:, 0:1, 0:2]          # wrist motion (path - shape, same for every joint)
    for chain in FINGERS:
        base = out[:, chain[0]:chain[0] + 1, 0:2]
        f = rng.uniform(1 - amount, 1 + amount)
        idx = list(chain[1:])
        out[:, idx, 0:2] = base + f * (out[:, idx, 0:2] - base)
    out[..., 2:4] = out[..., 0:2] + offset
    return out


def foreshorten(xy: np.ndarray, direction: float, k: float) -> np.ndarray:
    """Compress along one direction by k (0 < k <= 1): a hand tilted out of the image plane."""
    u = np.array([np.cos(direction), np.sin(direction)], np.float32)
    proj = (xy @ u)[..., None] * u
    return (xy - (1 - k) * proj).astype(np.float32)


def wander_path(t: int, rng: np.random.Generator, max_len: float = WANDER_MAX) -> np.ndarray:
    """A smooth drift of the whole hand, (t, 2) in hand lengths: a line with a slight bow, so its
    direction turns by well under half a circle (a circle would be a loop)."""
    s = np.linspace(0.0, 1.0, t)
    a, b = sorted(rng.uniform(-0.3, 1.3, 2))
    s = np.clip((s - a) / max(b - a, 0.2), 0.0, 1.0)
    s = s * s * (3 - 2 * s)                                # smoothstep: starts and stops gently
    theta = rng.uniform(0, 2 * np.pi)
    d = np.array([np.cos(theta), np.sin(theta)])
    n = np.array([-d[1], d[0]])
    length = rng.uniform(0.3, max_len)
    bow = rng.uniform(-0.35, 0.35) * length
    path = length * s[:, None] * d + (4 * bow * s * (1 - s))[:, None] * n
    return path.astype(np.float32)


def _label_name(label: Union[int, str, None]) -> Optional[str]:
    if label is None:
        return None
    return ALL_CLASSES[label] if isinstance(label, (int, np.integer)) else str(label)


def augment(clip: np.ndarray, rng: np.random.Generator, label: Union[int, str, None] = None) -> np.ndarray:
    """Return an augmented copy of one (T, 21, 5) clip. `label` (index or name) enables the pose-only wander."""
    out = clip.copy()
    if STRANGER and rng.random() < 0.7:
        out = finger_lengths(out, rng)
    if STRANGER and _label_name(label) in POSE_CLASSES and rng.random() < WANDER_P:
        out[..., 2:4] += wander_path(out.shape[0], rng)[:, None, :]
    angle = np.deg2rad(rng.uniform(-15, 15))
    scale = rng.uniform(0.85, 1.15)
    sx, sy = rng.uniform(0.9, 1.1), rng.uniform(0.9, 1.1)
    out[..., 0:2] = _rotate_scale(out[..., 0:2], angle, 1.0, sx, sy)          # shape: rotation only
    out[..., 2:4] = _rotate_scale(out[..., 2:4], angle, scale, sx, sy)        # path: rotation + size
    if STRANGER and rng.random() < 0.5:
        direction, k = rng.uniform(0, np.pi), rng.uniform(FORESHORTEN_MIN, 1.0)
        out[..., 0:2] = foreshorten(out[..., 0:2], direction, k)
        out[..., 2:4] = foreshorten(out[..., 2:4], direction, k)
    if rng.random() < 0.8:
        out = time_warp(out, rng)
    out[..., 0:4] += rng.normal(0.0, 0.02, size=out[..., 0:4].shape).astype(np.float32)
    if rng.random() < 0.3:  # simulate a few lost frames: hold the previous frame
        for i in rng.choice(np.arange(1, T_FRAMES), size=rng.integers(1, 4), replace=False):
            out[i] = out[i - 1]
    return out.astype(np.float32)
