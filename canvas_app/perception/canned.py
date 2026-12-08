"""MediaPipe's own (canned) hand-gesture recogniser + a heuristic wave detector.

Why: our learned models are trained on few people. MediaPipe's GestureRecognizer was trained on
a very large, diverse set, so for the STATIC gestures it is a strong second opinion for strangers
(judges). It also gives thumbs up / down, which the runtime uses as hands-free yes / no.

  Closed_Fist -> fist      Victory -> peace      Pointing_Up -> point
  Thumb_Up    -> yes       Thumb_Down -> no      Open_Palm -> (used by the wave detector)

The model file is models/gesture_recognizer.task (downloaded by tools/download_extra.bat).
Everything here degrades gracefully: if the file is missing, `available` is False.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CANNED_TO_OURS = {"Closed_Fist": "fist", "Victory": "peace", "Pointing_Up": "point",
                  "Thumb_Up": "thumbs_up", "Thumb_Down": "thumbs_down", "Open_Palm": "open_palm"}


@dataclass
class CannedResult:
    hand: str            # "right" / "left" (user's own hand)
    label: str           # our name (see CANNED_TO_OURS) or "none"
    score: float
    t: float


class CannedGestures:
    """Runs MediaPipe GestureRecognizer every `every_n` frames on a downscaled frame."""

    def __init__(self, model_path: Optional[Path] = None, every_n: int = 3, scale: float = 0.5,
                 frames_mirrored: bool = True) -> None:
        self.available = False
        self.error = ""
        self.every_n, self.scale, self.mirrored = every_n, scale, frames_mirrored
        self._n = 0
        self._last_ts = -1
        self.latest: Dict[str, CannedResult] = {}
        path = Path(model_path or PROJECT_ROOT / "models" / "gesture_recognizer.task")
        if not path.is_file():
            self.error = f"missing {path.name} (run tools/download_extra.bat)"
            return
        try:
            import mediapipe as mp
            opts = mp.tasks.vision.GestureRecognizerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
                running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=2,
                min_hand_detection_confidence=0.5, min_tracking_confidence=0.5)
            self._rec = mp.tasks.vision.GestureRecognizer.create_from_options(opts)
            self._mp = mp
            self.available = True
        except Exception as exc:  # noqa: BLE001
            self.error = repr(exc)

    def process(self, frame_bgr: np.ndarray, t: float) -> Dict[str, CannedResult]:
        if not self.available:
            return {}
        self._n += 1
        if self._n % self.every_n:
            # keep results fresh for ~0.3 s between runs
            self.latest = {k: v for k, v in self.latest.items() if t - v.t < 0.35}
            return self.latest
        import cv2
        small = cv2.resize(frame_bgr, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        ts = max(int(t * 1000), self._last_ts + 1)
        self._last_ts = ts
        res = self._rec.recognize_for_video(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), ts)
        out: Dict[str, CannedResult] = {}
        for gestures, handed in zip(res.gestures or [], res.handedness or []):
            side = handed[0].category_name.lower()
            if self.mirrored:
                side = "left" if side == "right" else "right"
            g = gestures[0]
            label = CANNED_TO_OURS.get(g.category_name, "none")
            if side not in out or g.score > out[side].score:
                out[side] = CannedResult(side, label, float(g.score), t)
        self.latest = out
        return out

    def close(self) -> None:
        if self.available:
            self._rec.close()


class HoldDetector:
    """Turns per-frame canned labels into events: a label must be held for `hold_s` seconds.

    Used for thumbs up / down (yes / no) and as a fallback for static gestures when the learned
    model is not available. After firing it needs the hand to change pose before firing again.
    """

    def __init__(self, hold_s: float = 0.45, min_score: float = 0.6) -> None:
        self.hold_s, self.min_score = hold_s, min_score
        self._since: Dict[str, Tuple[str, float]] = {}
        self._fired: Dict[str, str] = {}

    def update(self, results: Dict[str, CannedResult], t: float) -> List[CannedResult]:
        events: List[CannedResult] = []
        for side in ("right", "left"):
            r = results.get(side)
            label = r.label if r and r.score >= self.min_score else "none"
            prev = self._since.get(side)
            if prev is None or prev[0] != label:
                self._since[side] = (label, t)
                if self._fired.get(side) != label:
                    self._fired.pop(side, None)
                continue
            if label not in ("none", "open_palm") and t - prev[1] >= self.hold_s and self._fired.get(side) != label:
                self._fired[side] = label
                events.append(CannedResult(side, label, r.score if r else 0.0, t))
        return events


class WaveDetector:
    """Wave = open palm, upper part of the frame, wrist x changes direction >= 3 times in 1.6 s.

    Drives G_toggle until the learned "wave" class is trained (and stays as a fallback).
    """

    def __init__(self, window_s: float = 1.6, min_reversals: int = 3, min_amp: float = 0.6) -> None:
        self.window_s, self.min_rev, self.min_amp = window_s, min_reversals, min_amp
        self.buf: Dict[str, Deque[Tuple[float, float, float, bool]]] = {"right": deque(), "left": deque()}
        self._cool_until = 0.0

    @staticmethod
    def open_palm(lm: np.ndarray) -> bool:
        """All four fingers extended: tip further from the wrist than the PIP joint."""
        w = lm[0, :2]
        return all(np.linalg.norm(lm[tip, :2] - w) > np.linalg.norm(lm[pip, :2] - w) * 1.1
                   for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)))

    def update(self, hands, t: float) -> Optional[Tuple[str, float, float]]:
        """hands: List[HandState]. Returns (side, wrist_y, confidence) when a wave completes."""
        seen = {h.handedness.lower(): h for h in hands}
        for side, buf in self.buf.items():
            h = seen.get(side)
            if h is None:
                buf.clear()
                continue
            lm = h.landmarks
            scale = float(np.linalg.norm(lm[9, :2] - lm[0, :2])) or 0.1
            buf.append((t, float(lm[0, 0]) / scale, float(lm[0, 1]), self.open_palm(lm)))
            while buf and t - buf[0][0] > self.window_s:
                buf.popleft()
            if t < self._cool_until or len(buf) < 10:
                continue
            xs = np.array([b[1] for b in buf])
            palm = np.mean([b[3] for b in buf])
            if palm < 0.7 or xs.max() - xs.min() < self.min_amp:
                continue
            d = np.diff(xs)
            d = d[np.abs(d) > 0.02]
            reversals = int(np.sum(np.diff(np.sign(d)) != 0)) if len(d) > 2 else 0
            if reversals >= self.min_rev:
                y = float(np.mean([b[2] for b in buf]))
                self._cool_until = t + 1.5
                buf.clear()
                conf = min(1.0, 0.6 + 0.1 * reversals) * float(palm)
                return side, y, conf
        return None


def now() -> float:
    return time.perf_counter()
