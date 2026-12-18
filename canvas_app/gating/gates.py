"""Stage 1: should the system act at all?

G_toggle  engagement gate: switched on/off by the wave gesture near the face (or the UI).
I_intent  intent gate: was this movement / utterance deliberate? Rule-based version here;
          a learned gate (small MLP, ONNX) can replace the rule when trained (same features).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class EngagementToggle:
    """G_toggle. A wave near the face switches it ON (never off: live, normal hand movement read as a
    wave 40+ times in 5 minutes and kept switching the system off, after which every gesture was
    silently ignored). Off is the switch in the UI. A 1.5 s cooldown after any change."""

    def __init__(self, start_on: bool = False, cooldown_s: float = 1.5) -> None:
        self.on = start_on
        self.cooldown_s = cooldown_s
        self._last_flip = -math.inf
        self.history: List[Dict[str, object]] = []

    def on_wave(self, t: float, hand_y: float, face_present: bool, confidence: float,
                min_conf: float = 0.8) -> bool:
        """Returns True if this wave switched the system on."""
        near_face = hand_y < 0.55          # upper part of the frame, where the face is
        if self.on or confidence < min_conf or not near_face or t - self._last_flip < self.cooldown_s:
            return False
        self.on = True
        self._last_flip = t
        self.history.append({"t": t, "on": self.on, "source": "wave"})
        return True

    def set(self, on: bool, t: Optional[float] = None, source: str = "ui") -> None:
        self.on = bool(on)
        self._last_flip = time.perf_counter() if t is None else t
        self.history.append({"t": self._last_flip, "on": self.on, "source": source})

    @property
    def value(self) -> float:
        return 1.0 if self.on else 0.0


# Features the intent gate looks at (same list for the rule and the learned model).
INTENT_FEATURES = [
    "gesture_conf",      # calibrated recogniser confidence (0 if speech-only)
    "duration_s",        # how long the gesture lasted
    "speed_mean",        # mean hand speed (hand sizes per second)
    "speed_max",
    "accel_max",
    "in_region",         # 1 if the hand was inside the active region
    "face_present",
    "yaw_abs",           # degrees away from the screen
    "pitch_abs",
    "speech_cmd",        # 1 if speech also carried a command
    "asr_conf",
]


@dataclass
class IntentResult:
    value: float               # I_intent, 0 or 1
    prob: float                # probability the action was intended
    reason: str
    features: Dict[str, float] = field(default_factory=dict)


class IntentGate:
    def __init__(self, model_path: Optional[Path] = None, threshold: float = 0.5,
                 max_yaw: float = 35.0, max_pitch: float = 30.0) -> None:
        self.max_yaw, self.max_pitch = max_yaw, max_pitch
        self.threshold = threshold
        self.session = None
        self.meta: Dict[str, object] = {}
        path = Path(model_path or PROJECT_ROOT / "models" / "intent" / "intent_gate.onnx")
        if path.is_file():
            try:
                import onnxruntime as ort
                self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
                meta_path = path.with_suffix(".json")
                if meta_path.is_file():
                    self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    self.threshold = float(self.meta.get("threshold", threshold))
            except Exception:  # noqa: BLE001 - fall back to the rule
                self.session = None

    @property
    def mode(self) -> str:
        return "learned" if self.session is not None else "rule"

    def rule(self, f: Dict[str, float]) -> IntentResult:
        facing = f.get("face_present", 0) > 0 and f.get("yaw_abs", 90) <= self.max_yaw and \
            f.get("pitch_abs", 90) <= self.max_pitch
        speech_cmd = f.get("speech_cmd", 0) > 0
        gesture = f.get("gesture_conf", 0) > 0
        if speech_cmd and not gesture:
            # Spoken command: deliberate if the user faces the screen or speech is very clear.
            ok = facing or f.get("asr_conf", 0) >= 0.85
            return IntentResult(float(ok), 0.9 if ok else 0.2,
                                "spoken while facing screen" if ok else "spoken while looking away", f)
        if not f.get("in_region", 1):
            return IntentResult(0.0, 0.1, "hand outside the active area", f)
        # a swipe is a fast movement: a very sure recogniser (>= 0.95) may go up to 30 hand sizes/s
        # (12 Dec: a deliberate swipe down at 0.98 peaked at 15 and was rejected as "reaching")
        if f.get("speed_max", 0) > (30.0 if f.get("gesture_conf", 0) >= 0.95 else 12.0):
            return IntentResult(0.0, 0.2, "movement too fast (likely reaching)", f)
        if not facing and f.get("gesture_conf", 0) < 0.95 and not speech_cmd:
            return IntentResult(0.0, 0.3, "not facing the screen", f)
        return IntentResult(1.0, 0.85, "deliberate gesture", f)

    def __call__(self, f: Dict[str, float]) -> IntentResult:
        r = self.rule(f)
        if self.session is None:
            return r
        speech_only = f.get("speech_cmd", 0) > 0 and not f.get("gesture_conf", 0) > 0
        hard_reject = r.value == 0 and r.reason in ("hand outside the active area", "not facing the screen",
                                                    "spoken while looking away")
        if speech_only or hard_reject:
            return r                       # safety rules and speech stay rule-based
        x = np.array([[float(f.get(k, 0.0)) for k in INTENT_FEATURES]], dtype=np.float32)
        if not np.isfinite(x).all():
            # a missing feature (the hand lost for a few frames: speed = NaN) made p = NaN, which read as
            # "incidental": 18 Dec log, 6 deliberate loops / swipes at 0.86-0.99 were rejected. The rule
            # gate decides instead.
            return r
        prob = float(self.session.run(None, {"x": x})[0].reshape(-1)[-1])
        if not np.isfinite(prob):
            return r
        ok = prob >= self.threshold
        return IntentResult(float(ok), prob, f"learned gate p={prob:.2f}" + ("" if ok else " (looks incidental)"), f)


def motion_features(times: List[float], points: List[np.ndarray], hand_scale: float) -> Dict[str, float]:
    """Speed / acceleration of the wrist over a gesture, in hand sizes per second."""
    if len(times) < 3:
        return {"duration_s": 0.0, "speed_mean": 0.0, "speed_max": 0.0, "accel_max": 0.0}
    t = np.asarray(times, dtype=np.float64)
    p = np.asarray(points, dtype=np.float64)[:, :2] / max(hand_scale, 1e-3)
    ok = np.isfinite(t) & np.isfinite(p).all(axis=1)          # frames where the hand was lost: skipped
    t, p = t[ok], p[ok]
    if len(t) < 3:
        return {"duration_s": 0.0, "speed_mean": 0.0, "speed_max": 0.0, "accel_max": 0.0}
    dt = np.maximum(np.diff(t), 1e-3)
    v = np.linalg.norm(np.diff(p, axis=0), axis=1) / dt
    a = np.abs(np.diff(v)) / dt[1:] if len(v) > 1 else np.zeros(1)
    return {"duration_s": float(t[-1] - t[0]), "speed_mean": float(v.mean()),
            "speed_max": float(v.max()), "accel_max": float(a.max())}
