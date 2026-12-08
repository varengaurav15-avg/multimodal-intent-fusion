"""Live gesture recognition with a trained model (ONNX Runtime, CPU).

Keeps the last `window_s` seconds of landmarks for each hand, turns them into the same
(32, 21, 5) features used in training, and runs the model every frame.

A gesture only fires when ALL of these hold (this is what keeps false activations low):
  * the top class is not `none`,
  * its calibrated confidence is >= tau (chosen in training for <= 1% false activations),
  * the same class wins for `confirm_frames` frames in a row,
  * the hand is not in its refractory period (after firing, the hand must return to
    `none` before the same hand can fire again), so one swipe fires once.

Each fired gesture comes with its confidence and timing, which the intent gate uses.
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort

from canvas_app.common.config import TRACKING
from canvas_app.common.packet import HandState
from canvas_app.common.vocabulary import HANDS, NON_COMMAND
from canvas_app.learning.features import make_features

PROJECT_ROOT = Path(__file__).resolve().parents[2]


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


class GestureRecognizer:
    def __init__(self, name: str = "cnn", model_dir: Optional[Path] = None, window_s: float = 1.0,
                 min_frames: int = 12, confirm_frames: int = 3, tau: Optional[float] = None) -> None:
        model_dir = Path(model_dir or PROJECT_ROOT / "models" / "gesture")
        self.meta = json.loads((model_dir / f"{name}.json").read_text(encoding="utf-8"))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1          # tiny model: one thread avoids contention with MediaPipe
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model_dir / f"{name}.onnx"), opts,
                                            providers=["CPUExecutionProvider"])
        self.classes: List[str] = self.meta["classes"]
        self.none_idx = self.classes.index(NON_COMMAND)
        self.temperature = float(self.meta["temperature"])
        self.tau = float(self.meta["tau"] if tau is None else tau)
        self.window_s, self.min_frames, self.confirm = window_s, min_frames, confirm_frames
        self.aspect = TRACKING.camera_width / TRACKING.camera_height
        self.buffers: Dict[str, Deque[Tuple[float, np.ndarray]]] = {h: deque() for h in HANDS}
        self.streak: Dict[str, Tuple[int, int]] = {h: (-1, 0) for h in HANDS}   # (class, count)
        self.refractory: Dict[str, bool] = {h: False for h in HANDS}
        self.last_probs: Dict[str, Optional[np.ndarray]] = {h: None for h in HANDS}
        self.prototypes = None          # user enrollment (learning/enrollment.py)
        self.last_embedding: Dict[str, Optional[np.ndarray]] = {h: None for h in HANDS}

    def set_prototypes(self, prototypes) -> None:
        """Personal enrollment: blends model probabilities with similarity to the user's own clips."""
        self.prototypes = prototypes

    def _run(self, feats: np.ndarray):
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
            count = count + 1 if (k == cls and probs[k] >= self.tau) else (1 if probs[k] >= self.tau else 0)
            self.streak[side] = (k, count)
            if count >= self.confirm and not self.refractory[side]:
                self.refractory[side] = True
                pts = [p for _, p in buf]
                valid = [p for p in pts if not np.isnan(p).any()]
                scale = float(np.median([np.linalg.norm(p[9] - p[0]) for p in valid])) if valid else 0.1
                events.append(GestureEvent(self.classes[k], float(probs[k]), side, t,
                                           {c: float(p) for c, p in zip(self.classes, probs)},
                                           [tt for tt, _ in buf], [p[0].copy() for _, p in buf], scale))
        return events
