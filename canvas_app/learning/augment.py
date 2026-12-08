"""Training-time augmentation for (T, 21, 5) gesture clips.

What it varies, and why:
  rotation ±15°     people hold their hand at slightly different angles
  scale 0.85-1.15   hand size / distance estimate is never exact
  stretch x/y ±10%  camera aspect and hand proportions differ between people
  time warp         people perform the same gesture at different speeds
  jitter            MediaPipe landmarks wobble frame to frame
  frame drop        tracking briefly fails

What it never does: mirror left/right. A mirrored swipe_left becomes a rightward swipe,
which would teach the model the wrong label. The handedness channel (4) is left untouched.
"""
from __future__ import annotations

import numpy as np

from canvas_app.learning.features import T_FRAMES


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


def augment(clip: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return an augmented copy of one (T, 21, 5) clip."""
    out = clip.copy()
    angle = np.deg2rad(rng.uniform(-15, 15))
    scale = rng.uniform(0.85, 1.15)
    sx, sy = rng.uniform(0.9, 1.1), rng.uniform(0.9, 1.1)
    out[..., 0:2] = _rotate_scale(out[..., 0:2], angle, 1.0, sx, sy)          # shape: rotation only
    out[..., 2:4] = _rotate_scale(out[..., 2:4], angle, scale, sx, sy)        # path: rotation + size
    if rng.random() < 0.8:
        out = time_warp(out, rng)
    out[..., 0:4] += rng.normal(0.0, 0.02, size=out[..., 0:4].shape).astype(np.float32)
    if rng.random() < 0.3:  # simulate a few lost frames: hold the previous frame
        for i in rng.choice(np.arange(1, T_FRAMES), size=rng.integers(1, 4), replace=False):
            out[i] = out[i - 1]
    return out.astype(np.float32)
