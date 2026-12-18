"""Live gesture recognition with a trained model (ONNX Runtime, CPU).

Keeps the last `window_s` seconds of landmarks for each hand, turns them into the same
(32, 21, 5) features used in training, and runs the model every frame.

A gesture only fires when ALL of these hold (this is what keeps false activations low):
  * the top class is not `none`,
  * its calibrated confidence is >= tau (chosen in training for <= 1% false activations),
  * the same class wins for `confirm_frames` frames in a row,
  * the hand is not in its refractory period (after firing, the hand must return to
    `none` before the same hand can fire again), so one swipe fires once,
  * a motion gesture really moved inside the window (MOTION_MIN): the model read a still index
    finger as "loop" (12 Dec, live and in replay of recorded takes),
  * a fist is made with the hand up in view (WRIST_MAX_Y), not resting at the bottom edge.

Each fired gesture comes with its confidence and timing, which the intent gate uses.
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort

from canvas_app.common.config import TRACKING
from canvas_app.common.packet import HandState
from canvas_app.common.vocabulary import HANDS, NON_COMMAND
from canvas_app.learning.features import LIVE_MIN_FRAMES, LIVE_WINDOW_S, make_features

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# A motion gesture must move: path length inside the window, in hand lengths (wrist to middle knuckle).
# Replay of all 1,265 recorded takes (12 Dec model): every loop that fired on a real circle had a
# fingertip path >= 2.7; the 10 that fired on a still finger (before the circle started) had <= 0.8.
# Swipes and waves that fired correctly moved the wrist >= 0.53 (one outlier 0.08, a still hand).
# A rejected firing does not start the refractory period, so the real motion still fires right after.
MOTION_MIN: Dict[str, Tuple[str, float]] = {"loop": ("tip", 1.5), "swipe_left": ("wrist", 0.3),
                                            "swipe_down": ("wrist", 0.3), "wave": ("wrist", 0.3)}
# A fist counts only with the hand up in view (median wrist height in the window, 0 = top of the image,
# 1 = bottom). Strangers' resting hands at the bottom edge of the picture were read as fist (17 Dec,
# IPN Hand non-gesture windows that fired fist: wrist median 0.87; deliberate fists: ours 0.68 / p90 0.80,
# HaGRID's 0.70 / p90 0.79). Threshold chosen on the calibration half of the stranger people.
WRIST_MAX_Y: Dict[str, float] = {"fist": 0.84}


def path_length(pts: List[np.ndarray], aspect: float, scale: float, point: str) -> float:
    """Path of the wrist ("wrist") or index fingertip ("tip", also measured relative to the wrist,
    the larger counts) over the window, in hand lengths. Lost frames are skipped."""
    valid = [p for p in pts if not np.isnan(p).any()]
    if len(valid) < 2 or scale <= 0:
        return 0.0
    a = np.array([aspect, 1.0])
    wr = np.stack([p[0, :2] for p in valid]) * a
    if point == "wrist":
        paths = [wr]
    else:
        tip = np.stack([p[8, :2] for p in valid]) * a
        paths = [tip, tip - wr]
    return max(float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum()) for q in paths) / scale


@dataclass
class GestureEvent:
    label: str
    confidence: float
    hand: str               # "right" / "left"
    t_fired: float          # perf_counter seconds
    probs: Dict[str, float]
    times: List[float] = field(default_factory=list)          # window used for the decision
    wrist: List[np.ndarray] = field(default_factory=list)     # wrist (x, y) per frame, for the intent gate
    hand_scale: float = 0.1
    frames: List[np.ndarray] = field(default_factory=list)    # the window's landmarks (21, 3) per frame


class GestureRecognizer:
    def __init__(self, name: str = "cnn", model_dir: Optional[Path] = None, window_s: float = LIVE_WINDOW_S,
                 min_frames: int = LIVE_MIN_FRAMES, confirm_frames: Optional[int] = None,
                 tau: Optional[float] = None) -> None:
        model_dir = Path(model_dir or PROJECT_ROOT / "models" / "gesture")
        self.meta = json.loads((model_dir / f"{name}.json").read_text(encoding="utf-8"))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1          # tiny model: one thread avoids contention with MediaPipe
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.model_path: Optional[Path] = model_dir / f"{name}.onnx"
        self.session = ort.InferenceSession(str(self.model_path), opts, providers=["CPUExecutionProvider"])
        self.runner:Optional[Callable[[np.ndarray], Tuple[np.ndarray, Optional[np.ndarray]]]] = None
        self._setup(self.meta["classes"], float(self.meta["temperature"]),
                    float(self.meta["tau"] if tau is None else tau), window_s, min_frames,
                    int(self.meta.get("confirm_frames", 3) if confirm_frames is None else confirm_frames))
        # per-gesture thresholds (stranger_eval --pick-tau): only ever stricter than tau
        self.tau_class = {str(k): float(v) for k, v in self.meta.get("tau_class", {}).items()}

    @classmethod
    def from_runner(cls, runner: Callable[[np.ndarray], Tuple[np.ndarray, Optional[np.ndarray]]],
                    classes: List[str], temperature: float, tau: float, aspect: Optional[float] = None,
                    window_s: float = LIVE_WINDOW_S, min_frames: int = LIVE_MIN_FRAMES,
                    confirm_frames: int = 3) -> "GestureRecognizer":
        """Same live logic driven by an in-memory model: runner(features) -> (logits, embedding).
        Used by training to score models the way the live system will actually run them."""
        self = cls.__new__(cls)
        self.meta, self.session, self.runner, self.model_path = {}, None, runner, None
        self._setup(classes, temperature, tau, window_s, min_frames, confirm_frames)
        if aspect is not None:
            self.aspect = aspect
        return self

    def _setup(self, classes: List[str], temperature: float, tau: float, window_s: float,
               min_frames: int, confirm_frames: int) -> None:
        self.classes = list(classes)
        self.none_idx = self.classes.index(NON_COMMAND)
        self.temperature = temperature
        self.tau = tau
        self.tau_class: Dict[str, float] = {}
        self.window_s, self.min_frames, self.confirm = window_s, min_frames, confirm_frames
        self.aspect = TRACKING.camera_width / TRACKING.camera_height
        self.prototypes = None          # user enrollment (learning/enrollment.py)
        self.rejected_still = 0         # motion gestures refused because the hand did not move
        self.rejected_low = 0           # poses refused because the hand rested at the bottom edge
        self.reset()

    def reset(self) -> None:
        """Forget all hand history (keeps the model, thresholds and prototypes)."""
        self.buffers: Dict[str, Deque[Tuple[float, np.ndarray]]] = {h: deque() for h in HANDS}
        self.streak: Dict[str, Tuple[int, int]] = {h: (-1, 0) for h in HANDS}   # (class, count)
        self.refractory: Dict[str, bool] = {h: False for h in HANDS}
        self.last_probs: Dict[str, Optional[np.ndarray]] = {h: None for h in HANDS}
        self.last_embedding: Dict[str, Optional[np.ndarray]] = {h: None for h in HANDS}

    def threshold(self, label: str) -> float:
        """Confidence needed to fire `label`: tau, or a stricter per-gesture value."""
        return max(self.tau, self.tau_class.get(label, 0.0))

    def set_prototypes(self, prototypes) -> None:
        """Personal enrollment: blends model probabilities with similarity to the user's own clips."""
        self.prototypes = prototypes

    def _run(self, feats: np.ndarray):
        if self.runner is not None:
            logits, emb = self.runner(feats)
            logits = np.asarray(logits, np.float64) / self.temperature
        else:
            outs = self.session.run(None, {"x": feats[None].astype(np.float32)})
            logits = outs[0][0] / self.temperature
            emb = outs[1][0] if len(outs) > 1 else None
        e = np.exp(logits - logits.max())
        return e / e.sum(), emb

    def _probs(self, feats: np.ndarray, side: str = "right") -> np.ndarray:
        probs, emb = self._run(feats)
        self.last_embedding[side] = emb
        if self.prototypes is not None and emb is not None:
            probs = self.prototypes.adjust(probs, emb, self.classes)
        return probs

    def update(self, hands: List[HandState], t: float) -> List[GestureEvent]:
        """Feed one frame's hands; returns gestures that fired on this frame."""
        seen = {h.handedness.lower(): h for h in hands}
        events: List[GestureEvent] = []
        for side in HANDS:
            buf = self.buffers[side]
            if side in seen:
                buf.append((t, seen[side].landmarks[:, :2].copy()))
            elif buf:
                buf.append((t, np.full((21, 2), np.nan, np.float32)))  # hand lost this frame
            while buf and t - buf[0][0] > self.window_s:
                buf.popleft()
            if len(buf) < self.min_frames or side not in seen:
                self.streak[side] = (-1, 0)
                self.last_probs[side] = None
                if not buf or np.isnan(buf[-1][1]).all():
                    self.refractory[side] = False
                continue
            feats = make_features(np.stack([p for _, p in buf]), side, self.aspect)
            if feats is None:
                continue
            probs = self._probs(feats, side)
            self.last_probs[side] = probs
            k = int(probs.argmax())
            if k == self.none_idx:
                self.refractory[side] = False
                self.streak[side] = (k, 0)
                continue
            cls, count = self.streak[side]
            sure = probs[k] >= self.threshold(self.classes[k])
            count = count + 1 if (k == cls and sure) else (1 if sure else 0)
            self.streak[side] = (k, count)
            if count >= self.confirm and not self.refractory[side]:
                pts = [p for _, p in buf]
                valid = [p for p in pts if not np.isnan(p).any()]
                scale = float(np.median([np.linalg.norm(p[9] - p[0]) for p in valid])) if valid else 0.1
                need = MOTION_MIN.get(self.classes[k])
                if need is not None:
                    a = np.array([self.aspect, 1.0])
                    scale_a = float(np.median([np.linalg.norm((p[9, :2] - p[0, :2]) * a) for p in valid])) \
                        if valid else 0.0
                    if path_length(pts, self.aspect, scale_a, need[0]) < need[1]:
                        self.rejected_still += 1
                        continue                   # still hand: not this motion gesture (yet)
                low = WRIST_MAX_Y.get(self.classes[k])
                if low is not None and valid and float(np.median([p[0, 1] for p in valid])) > low:
                    self.rejected_low += 1
                    continue                       # hand resting at the bottom edge: not a deliberate pose
                self.refractory[side] = True
                events.append(GestureEvent(self.classes[k], float(probs[k]), side, t,
                                           {c: float(p) for c, p in zip(self.classes, probs)},
                                           [tt for tt, _ in buf], [p[0].copy() for _, p in buf], scale,
                                           [p.copy() for _, p in buf]))
        return events
