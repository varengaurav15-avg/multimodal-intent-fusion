"""Turn raw hand landmarks into the model input tensor, shared by all four recognisers.

Input to every model: an array of shape (T, V, C) = (32 frames, 21 joints, 5 channels).

Per joint and frame:
  0-1  shape     joint position relative to the wrist in the SAME frame, divided by hand size.
                 Describes the hand pose (fist vs peace vs point), independent of where the
                 hand is and how far it is from the camera.
  2-3  path      joint position relative to the wrist in the FIRST frame, divided by hand size.
                 Describes the motion (swipe, loop, wave), still independent of distance.
  4    hand      +1 for the right hand, -1 for the left. Lets one model learn both hands
                 without mirroring clips (mirroring would turn swipe_left into a right swipe).

Only x and y are used. MediaPipe's z is noisy on a webcam, and the HaGRID landmarks used
for pretraining are 2D, so x/y keeps both sources in the same format.

x is multiplied by the frame aspect ratio first, so distances are measured in the same unit
horizontally and vertically (landmarks are normalised separately to width and height).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

T_FRAMES = 32
N_JOINTS = 21
N_CHANNELS = 5
WRIST, MIDDLE_MCP = 0, 9
DEFAULT_ASPECT = 640 / 480
MAX_MISSING_FRACTION = 0.5
# What the live recogniser looks at (learning/recognizer.py). Training adds crops of this length
# and scores models through the same logic, so training and the live system see the same input.
LIVE_WINDOW_S = 1.0
LIVE_MIN_FRAMES = 12


def fill_missing(points: np.ndarray) -> Optional[np.ndarray]:
    """Linearly interpolate frames where the hand was lost (rows of NaN).

    points: (N, 21, 2). Returns None if too many frames are missing to trust the clip.
    """
    n = points.shape[0]
    ok = ~np.isnan(points).any(axis=(1, 2))
    if n == 0 or ok.sum() < max(2, int(np.ceil(n * (1 - MAX_MISSING_FRACTION)))):
        return None
    if ok.all():
        return points
    idx = np.arange(n)
    good = idx[ok]
    flat = points.reshape(n, -1).copy()
    for c in range(flat.shape[1]):
        flat[~ok, c] = np.interp(idx[~ok], good, flat[good, c])
    return flat.reshape(points.shape)


def resample(points: np.ndarray, t_out: int = T_FRAMES) -> np.ndarray:
    """Resample a (N, 21, 2) sequence to t_out frames by linear interpolation."""
    n = points.shape[0]
    if n == t_out:
        return points.astype(np.float32)
    if n == 1:
        return np.repeat(points, t_out, axis=0).astype(np.float32)
    src = np.linspace(0.0, n - 1, t_out)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    w = (src - lo)[:, None, None]
    return ((1 - w) * points[lo] + w * points[hi]).astype(np.float32)


def hand_scale(points: np.ndarray) -> float:
    """Median wrist-to-middle-knuckle distance: a size reference that ignores finger pose."""
    d = np.linalg.norm(points[:, MIDDLE_MCP] - points[:, WRIST], axis=-1)
    return float(max(np.median(d), 1e-3))


def make_features(landmarks: np.ndarray, handedness: str, aspect: float = DEFAULT_ASPECT,
                  t_out: int = T_FRAMES) -> Optional[np.ndarray]:
    """Raw clip -> (T, 21, 5) float32 features, or None if the clip is unusable.

    landmarks: (N, 21, 2 or 3) normalised image coordinates; NaN rows = hand not found.
    handedness: "Right" or "Left" (case-insensitive).
    """
    pts = np.asarray(landmarks, dtype=np.float64)[..., :2].copy()
    pts[..., 0] *= aspect
    pts = fill_missing(pts)
    if pts is None:
        return None
    pts = resample(pts, t_out)
    scale = hand_scale(pts)
    shape = (pts - pts[:, WRIST:WRIST + 1]) / scale
    path = (pts - pts[0, WRIST]) / scale
    side = 1.0 if handedness.lower().startswith("r") else -1.0
    hand = np.full(pts.shape[:2] + (1,), side)
    return np.concatenate([shape, path, hand], axis=-1).astype(np.float32)


def static_features(frame_landmarks: np.ndarray, handedness: str, aspect: float = 1.0) -> np.ndarray:
    """One still hand pose -> (T, 21, 5) with no motion (used for HaGRID pretraining)."""
    clip = np.repeat(np.asarray(frame_landmarks, dtype=np.float64)[None, :, :2], T_FRAMES, axis=0)
    feats = make_features(clip, handedness, aspect=aspect)
    assert feats is not None
    return feats
