"""Procedurally generated gesture clips, ONLY for testing that the pipeline runs end to end.

These are not real hand data. Accuracy on them says nothing about real performance.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from canvas_app.common.vocabulary import ALL_CLASSES
from canvas_app.learning.dataset import save_clip

# finger order: thumb, index, middle, ring, pinky ; 1 = extended
SHAPES = {
    "point": (0, 1, 0, 0, 0), "pinch": (1, 1, 0, 0, 0), "open": (1, 1, 1, 1, 1),
    "peace": (0, 1, 1, 0, 0), "fist": (0, 0, 0, 0, 0),
}
BASES = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
ANGLES = [-0.9, -0.3, 0.0, 0.3, 0.6]


def hand_pose(shape, size, rot, rng):
    pts = np.zeros((21, 2))
    for f, (ext, chain) in enumerate(zip(SHAPES[shape], BASES)):
        a = ANGLES[f] + rot - np.pi / 2
        length = (1.0 if ext else 0.35) * size
        for j, idx in enumerate(chain):
            r = length * (j + 1) / 4 + (0.25 * size if not ext and j > 1 else 0)
            pts[idx] = [np.cos(a) * r, np.sin(a) * r]
    if shape == "pinch":
        pts[4] = pts[8] + rng.normal(0, 0.003, 2)
    return pts


def motion(label, n, rng):
    t = np.linspace(0, 1, n)[:, None]
    if label == "swipe_down":
        return np.hstack([0 * t, 0.35 * t])
    if label == "swipe_left":
        return np.hstack([-0.35 * t, 0 * t])
    if label == "loop":
        return 0.06 * np.hstack([np.cos(2 * np.pi * t) - 1, np.sin(2 * np.pi * t)])
    if label == "wave":
        return np.hstack([0.08 * np.sin(4 * np.pi * t), 0 * t])
    if label == "pinch_drag":
        d = rng.normal(0, 1, 2); d /= np.linalg.norm(d)
        return 0.2 * t * d
    if label == "none":
        return np.cumsum(rng.normal(0, 0.006, (n, 2)), axis=0)
    return rng.normal(0, 0.002, (n, 2))   # held poses


SHAPE_OF = {"point": "point", "pinch_drag": "pinch", "swipe_down": "open", "peace": "peace",
            "loop": "point", "swipe_left": "open", "fist": "fist", "wave": "open"}


def make_dataset(root: Path, users=6, per_class=12, seed=0):
    rng = np.random.default_rng(seed)
    for u in range(users):
        size, rot0, speed = rng.uniform(0.08, 0.12), rng.uniform(-0.2, 0.2), rng.uniform(0.8, 1.2)
        for label in ALL_CLASSES:
            for k in range(per_class):
                n = int(rng.integers(24, 40) * speed)
                shape = SHAPE_OF.get(label) or str(rng.choice(list(SHAPES)))
                pose = hand_pose(shape, size, rot0 + rng.normal(0, 0.1), rng)
                start = rng.uniform(0.3, 0.6, 2)
                path = motion(label, n, rng)
                lm = start + path[:, None, :] + pose[None] + rng.normal(0, 0.002, (n, 21, 2))
                lm = np.concatenate([lm, np.zeros((n, 21, 1))], axis=-1).astype(np.float32)
                lm[:, :, 0] /= 640 / 480          # store like MediaPipe (x normalised to width)
                if rng.random() < 0.2:
                    lm[rng.integers(1, n - 1)] = np.nan
                hand = "Right" if rng.random() < 0.6 else "Left"
                save_clip(root / f"U{u}" / label / f"{k:03d}.npz", lm, np.arange(n) / 30.0, hand,
                          label, f"U{u}")
