"""Recording tool backend: guided gesture clips and everyday-movement ('none') sessions.

The UI shows an animated hand demonstrating the gesture, counts down, then calls start().
Frames are captured from the live hand tracker until the fixed window ends; the clip is
checked (hand visible enough) and saved in the training format (learning/dataset.py).
Long 'none' recordings are cut into overlapping 1.2 s windows automatically.

The same recorder saves enrollment clips into a user's profile.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from canvas_app.common.vocabulary import ALL_CLASSES, NON_COMMAND
from canvas_app.learning.dataset import save_clip
from canvas_app.learning.features import DEFAULT_ASPECT, make_features

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLIP_DIR = PROJECT_ROOT / "data" / "clips"

WINDOW_S = {"point": 1.4, "pinch_drag": 1.8, "swipe_down": 1.2, "peace": 1.4, "loop": 1.8,
            "swipe_left": 1.2, "fist": 1.6, "wave": 2.0, NON_COMMAND: 30.0}
INSTRUCTIONS = {
    "point": "Point your index finger at the screen and hold it",
    "pinch_drag": "Pinch thumb and index together, move your hand, then release",
    "swipe_down": "Flick your open hand quickly downward",
    "peace": "Show a peace sign (index + middle finger) and hold it",
    "loop": "Draw a small circle in the air with your index finger",
    "swipe_left": "Flick your open hand quickly to your left",
    "fist": "Make a fist and hold it for a second",
    "wave": "Wave your open palm side to side twice, near your face",
    NON_COMMAND: "Move naturally: reach for things, scratch, gesture while talking, type...",
}
NONE_WINDOW_S, NONE_STRIDE_S = 1.2, 0.6
MAX_MISSING = 0.3


@dataclass
class Take:
    label: str
    hand: str
    user: str
    started: float
    duration: float
    target_dir: Path
    times: List[float] = field(default_factory=list)
    frames: List[np.ndarray] = field(default_factory=list)


@dataclass
class TakeResult:
    ok: bool
    message: str
    saved: List[str]
    preview: List[List[List[float]]]       # downsampled (frames, 21, 2) for the UI replay
    missing_fraction: float
    label: str
    hand: str


class ClipRecorder:
    def __init__(self) -> None:
        self.take: Optional[Take] = None
        self.last_saved: List[Path] = []
        self.counts: Dict[str, int] = {}

    @property
    def recording(self) -> bool:
        return self.take is not None

    def start(self, label: str, hand: str, user: str, target_dir: Optional[Path] = None,
              duration: Optional[float] = None) -> Dict[str, object]:
        if label not in ALL_CLASSES:
            raise ValueError(f"unknown gesture {label!r}")
        if hand.lower() not in ("left", "right"):
            raise ValueError("hand must be left or right")
        d = Path(target_dir or CLIP_DIR / user / label)
        self.take = Take(label, hand.lower(), user, time.perf_counter(),
                         float(duration or WINDOW_S[label]), d)
        return {"label": label, "hand": hand, "duration": self.take.duration,
                "instruction": INSTRUCTIONS[label]}

    def feed(self, hands, t: float) -> Optional[TakeResult]:
        """Call every frame with the tracker's hands; returns a result when the take ends."""
        take = self.take
        if take is None:
            return None
        if t < take.started:
            return None
        match = next((h for h in hands if h.handedness.lower() == take.hand), None)
        take.times.append(t)
        take.frames.append(match.landmarks.copy() if match is not None
                           else np.full((21, 3), np.nan, np.float32))
        if t - take.started >= take.duration:
            return self.finish()
        return None

    def cancel(self) -> None:
        self.take = None

    def finish(self) -> TakeResult:
        take = self.take
        self.take = None
        assert take is not None
        lm = np.stack(take.frames) if take.frames else np.zeros((0, 21, 3), np.float32)
        ts = np.asarray(take.times)
        missing = float(np.isnan(lm[:, 0, 0]).mean()) if len(lm) else 1.0
        preview = np.nan_to_num(lm[:: max(1, len(lm) // 24), :, :2]).round(4).tolist() if len(lm) else []
        if missing > MAX_MISSING or len(lm) < 8:
            return TakeResult(False, "Hand not visible enough. Keep it inside the frame and try again.",
                              [], preview, missing, take.label, take.hand)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        saved: List[Path] = []
        if take.label == NON_COMMAND:
            fps = len(ts) / max(ts[-1] - ts[0], 1e-3)
            win, stride = int(NONE_WINDOW_S * fps), int(NONE_STRIDE_S * fps)
            for i, s in enumerate(range(0, max(len(lm) - win, 0) + 1, max(stride, 1))):
                seg = lm[s:s + win]
                if np.isnan(seg[:, 0, 0]).mean() > MAX_MISSING or make_features(seg, take.hand) is None:
                    continue
                path = take.target_dir / f"{stamp}_{take.hand}_{i:03d}.npz"
                save_clip(path, seg, ts[s:s + win], take.hand.capitalize(), take.label, take.user, DEFAULT_ASPECT)
                saved.append(path)
        else:
            if make_features(lm, take.hand) is None:
                return TakeResult(False, "Too many frames without the hand. Try again.", [], preview,
                                  missing, take.label, take.hand)
            path = take.target_dir / f"{stamp}_{take.hand}.npz"
            save_clip(path, lm, ts, take.hand.capitalize(), take.label, take.user, DEFAULT_ASPECT)
            saved.append(path)
        self.last_saved = saved
        key = f"{take.user}/{take.label}/{take.hand}"
        self.counts[key] = self.counts.get(key, 0) + len(saved)
        return TakeResult(True, f"Saved {len(saved)} clip(s)", [str(p) for p in saved], preview, missing,
                          take.label, take.hand)

    def delete_last(self) -> int:
        n = 0
        for p in self.last_saved:
            if p.exists():
                p.unlink()
                n += 1
        self.last_saved = []
        return n


def dataset_counts(root: Path = CLIP_DIR) -> Dict[str, Dict[str, int]]:
    """{user: {label: n_clips}} for the recording dashboard."""
    out: Dict[str, Dict[str, int]] = {}
    if not root.is_dir():
        return out
    for user_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        out[user_dir.name] = {lab.name: len(list(lab.glob("*.npz"))) for lab in user_dir.iterdir() if lab.is_dir()}
    return out
