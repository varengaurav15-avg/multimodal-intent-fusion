"""Per-user gaze calibration: head yaw/pitch -> a point on the screen.

"Gaze" in this project is head direction, not eye tracking. Each user looks at three
targets (centre, right edge, bottom edge) while the face tracker records their raw head
angles. From that we build a linear map:

    x = 0.5 + 0.5 * (yaw   - yaw_centre)   / (yaw_right    - yaw_centre)
    y = 0.5 + 0.5 * (pitch - pitch_centre) / (pitch_bottom - pitch_centre)

Using the measured right and bottom angles (not fixed signs) means the map works whatever
sign convention the camera, mirroring or pose matrix uses. It assumes the user's head
range is roughly symmetric left/right and up/down, which holds when the user sits
centred in front of the screen.

The calibration also measures how much the head jitters while holding still. That jitter,
converted to screen units, is `sigma`: how spread out the gaze point is. Stage 2 uses it to
turn the gaze point into a probability P_z over targets (a wider sigma for a less precise
user means gaze counts as weaker evidence).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple  # noqa: F401

import numpy as np

from canvas_app.perception.hands import OneEuroFilter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CALIBRATION_DIR = PROJECT_ROOT / "data" / "calibration"

TARGETS: Dict[str, Tuple[float, float]] = {  # screen position of each calibration target
    "centre": (0.5, 0.5),
    "right": (1.0, 0.5),
    "bottom": (0.5, 1.0),
}
MIN_RANGE_DEG = 4.0       # right/bottom must be at least this far from centre
MAX_HOLD_STD_DEG = 2.5    # head must be this steady while a target is sampled
MIN_FACE_FRACTION = 0.7   # face must be found in at least 70% of the frames
SIGMA_FLOOR = 0.04        # never claim gaze is sharper than 4% of the screen


def angle_diff(a: float, b: float) -> float:
    """Shortest signed difference a - b in degrees."""
    return (a - b + 180.0) % 360.0 - 180.0


@dataclass
class TargetSample:
    """Head angles recorded while the user looked at one target."""
    yaw: float
    pitch: float
    yaw_std: float
    pitch_std: float
    n_frames: int


def summarise_samples(angles: Sequence[Optional[Tuple[float, float]]]) -> Tuple[Optional[TargetSample], str]:
    """Turn raw per-frame (yaw, pitch) readings into one TargetSample, or explain why not.

    `angles` holds one entry per frame; None means no face was found in that frame.
    """
    total = len(angles)
    found = [a for a in angles if a is not None]
    if total == 0 or len(found) / total < MIN_FACE_FRACTION:
        return None, "Face not found often enough. Face the camera and try again."
    yaws = np.array([a[0] for a in found])
    pitches = np.array([a[1] for a in found])
    # Circular-safe mean: centre on the first reading before averaging.
    ref = yaws[0]
    yaws = ref + np.array([angle_diff(y, ref) for y in yaws])
    yaw_std, pitch_std = float(yaws.std()), float(pitches.std())
    if max(yaw_std, pitch_std) > MAX_HOLD_STD_DEG:
        return None, "Head moved while sampling. Keep looking at the dot and hold still."
    return TargetSample(float(yaws.mean()), float(pitches.mean()), yaw_std, pitch_std, len(found)), ""


@dataclass
class GazeCalibration:
    user: str
    yaw_centre: float
    pitch_centre: float
    yaw_right: float
    pitch_bottom: float
    sigma_x: float
    sigma_y: float
    created: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))

    @classmethod
    def from_samples(cls, user: str, samples: Dict[str, TargetSample]) -> "GazeCalibration":
        c, r, b = samples["centre"], samples["right"], samples["bottom"]
        yaw_range = angle_diff(r.yaw, c.yaw)
        pitch_range = b.pitch - c.pitch
        if abs(yaw_range) < MIN_RANGE_DEG:
            raise ValueError(
                f"Turn your head further towards the right edge (moved only {abs(yaw_range):.1f} deg).")
        if abs(pitch_range) < MIN_RANGE_DEG:
            raise ValueError(
                f"Tilt your head further towards the bottom edge (moved only {abs(pitch_range):.1f} deg).")
        # Jitter in degrees -> screen units: 0.5 screen = full calibrated range.
        yaw_jitter = max(s.yaw_std for s in samples.values())
        pitch_jitter = max(s.pitch_std for s in samples.values())
        sigma_x = max(SIGMA_FLOOR, 0.5 * yaw_jitter / abs(yaw_range))
        sigma_y = max(SIGMA_FLOOR, 0.5 * pitch_jitter / abs(pitch_range))
        return cls(user, c.yaw, c.pitch, r.yaw, b.pitch, sigma_x, sigma_y)

    def to_screen(self, yaw: float, pitch: float, clamp: bool = True) -> Tuple[float, float]:
        x = 0.5 + 0.5 * angle_diff(yaw, self.yaw_centre) / angle_diff(self.yaw_right, self.yaw_centre)
        y = 0.5 + 0.5 * (pitch - self.pitch_centre) / (self.pitch_bottom - self.pitch_centre)
        if clamp:
            x, y = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
        return x, y

    # ---- persistence
    @staticmethod
    def path_for(user: str) -> Path:
        safe = "".join(ch for ch in user.lower() if ch.isalnum() or ch in "-_") or "default"
        return CALIBRATION_DIR / f"{safe}.json"

    def save(self) -> Path:
        path = self.path_for(self.user)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, user: str) -> "GazeCalibration":
        return cls(**json.loads(cls.path_for(user).read_text(encoding="utf-8")))

    @classmethod
    def load_latest(cls) -> Optional["GazeCalibration"]:
        files = sorted(CALIBRATION_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime)
        if not files:
            return None
        return load_calibration(files[-1])


class GazeMapper:
    """Live gaze point: raw head angles -> calibrated, smoothed screen point."""

    def __init__(self, calibration: GazeCalibration, min_cutoff: float = 0.8, beta: float = 0.02) -> None:
        self.cal = calibration
        self._fx = OneEuroFilter(min_cutoff, beta)
        self._fy = OneEuroFilter(min_cutoff, beta)

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()

    def update(self, raw_yaw: Optional[float], raw_pitch: Optional[float],
               t: float) -> Optional[Tuple[float, float]]:
        if raw_yaw is None or raw_pitch is None:
            self.reset()
            return None
        x, y = self.cal.to_screen(raw_yaw, raw_pitch)
        # Filters run on a 0..1000 scale (same as the hand cursor).
        return self._fx(x * 1000.0, t) / 1000.0, self._fy(y * 1000.0, t) / 1000.0

    @property
    def sigma(self) -> Tuple[float, float]:
        return self.cal.sigma_x, self.cal.sigma_y


def gaze_probabilities(point: Optional[Tuple[float, float]], sigma: Tuple[float, float],
                       targets: Dict[str, Tuple[float, float]]) -> Dict[str, float]:
    """P_z over targets: a Gaussian around the gaze point, normalised to sum to 1.

    With no gaze point (face lost) every target gets the same probability, so gaze adds no
    information and cannot tip the decision.
    """
    if not targets:
        return {}
    if point is None:
        return {k: 1.0 / len(targets) for k in targets}
    gx, gy = point
    sx, sy = sigma
    logits = {k: -0.5 * (((tx - gx) / sx) ** 2 + ((ty - gy) / sy) ** 2) for k, (tx, ty) in targets.items()}
    m = max(logits.values())
    w = {k: math.exp(v - m) for k, v in logits.items()}
    total = sum(w.values())
    return {k: v / total for k, v in w.items()}


# =====================================================================================
# v2: smooth-pursuit calibration (Face ID-style)
#
# A dot glides around the screen for ~14 s; the user follows it with their head. Every
# frame gives a pair (head yaw/pitch -> dot position). A quadratic map is fitted to
# hundreds of pairs (instead of 3 points), with:
#   * lag compensation: people trail a moving dot by ~0.1-0.3 s; the best lag is searched,
#   * outlier rejection: samples > 2.5 sigma from the fit (blinks, glances away) are dropped,
#   * honest uncertainty: sigma = the remaining error, used for P_z,
#   * a check phase on fixed dots that reports the error as % of the screen.
# =====================================================================================

PURSUIT_SECONDS = 14.0


def pursuit_dot(t: float, duration: float = PURSUIT_SECONDS) -> Tuple[float, float]:
    """Dot position at time t (seconds since start): a slow loop + figure-eight over the screen."""
    u = max(0.0, min(1.0, t / duration))
    if u < 0.45:                                    # one big loop
        a = 2 * math.pi * (u / 0.45) - math.pi / 2
        return 0.5 + 0.40 * math.cos(a), 0.5 + 0.38 * math.sin(a)
    v = (u - 0.45) / 0.55                           # figure-eight through the centre
    a = 2 * math.pi * v
    return 0.5 + 0.40 * math.sin(a), 0.5 + 0.30 * math.sin(2 * a)


def _features(dy: np.ndarray, dp: np.ndarray) -> np.ndarray:
    return np.stack([np.ones_like(dy), dy, dp, dy * dy, dp * dp, dy * dp], axis=1)


@dataclass
class GazeModel:
    """Quadratic head-angle -> screen map from smooth-pursuit calibration."""
    user: str
    yaw_ref: float
    pitch_ref: float
    coef_x: List[float]
    coef_y: List[float]
    sigma_x: float
    sigma_y: float
    lag_s: float
    n_samples: int
    check_error: Optional[float] = None
    kind: str = "pursuit"
    created: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))

    def to_screen(self, yaw: float, pitch: float, clamp: bool = True) -> Tuple[float, float]:
        dy = np.array([angle_diff(yaw, self.yaw_ref)])
        dp = np.array([pitch - self.pitch_ref])
        f = _features(dy, dp)[0]
        x, y = float(f @ np.asarray(self.coef_x)), float(f @ np.asarray(self.coef_y))
        if clamp:
            x, y = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
        return x, y

    @staticmethod
    def path_for(user: str) -> Path:
        return GazeCalibration.path_for(user)

    def save(self, path: Optional[Path] = None) -> Path:
        path = Path(path or self.path_for(self.user))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return path


def load_calibration(path: Path):
    """Load either calibration kind (3-point GazeCalibration or pursuit GazeModel)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("kind") == "pursuit":
        return GazeModel(**data)
    return GazeCalibration(**data)


class PursuitCollector:
    """Collects (time, dot, head angles) while the dot moves, then fits a GazeModel."""

    def __init__(self, user: str) -> None:
        self.user = user
        self.t: List[float] = []
        self.dot: List[Tuple[float, float]] = []
        self.ang: List[Optional[Tuple[float, float]]] = []
        self.check: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []

    def add(self, t: float, dot: Tuple[float, float], yaw: Optional[float], pitch: Optional[float]) -> None:
        self.t.append(t)
        self.dot.append(dot)
        self.ang.append(None if yaw is None or pitch is None else (yaw, pitch))

    @property
    def face_fraction(self) -> float:
        return sum(a is not None for a in self.ang) / max(len(self.ang), 1)

    def fit(self, lags: Sequence[float] = tuple(np.arange(0.0, 0.42, 0.03)), ridge: float = 1e-3) -> GazeModel:
        ok = [i for i, a in enumerate(self.ang) if a is not None]
        if len(ok) < 60 or self.face_fraction < 0.6:
            raise ValueError("Face lost too often. Face the screen in good light and try again.")
        t = np.asarray(self.t)
        dots = np.asarray(self.dot)
        ang = np.array([self.ang[i] for i in ok])
        tt = t[ok]
        yaw_ref, pitch_ref = float(np.median(ang[:, 0])), float(np.median(ang[:, 1]))
        dy = np.array([angle_diff(a, yaw_ref) for a in ang[:, 0]])
        dp = ang[:, 1] - pitch_ref
        if np.ptp(dy) < MIN_RANGE_DEG or np.ptp(dp) < MIN_RANGE_DEG:
            raise ValueError("Move your head more to follow the dot all the way to the edges.")
        X = _features(dy, dp)
        best = None
        for lag in lags:
            tx = np.interp(tt - lag, t, dots[:, 0])
            ty = np.interp(tt - lag, t, dots[:, 1])
            keep = np.ones(len(tt), bool)
            for _ in range(3):                       # fit, drop outliers, refit
                A = X[keep]
                reg = ridge * np.eye(A.shape[1])
                cx = np.linalg.solve(A.T @ A + reg, A.T @ tx[keep])
                cy = np.linalg.solve(A.T @ A + reg, A.T @ ty[keep])
                rx, ry = X @ cx - tx, X @ cy - ty
                err = np.hypot(rx, ry)
                s = err[keep].std() + 1e-6
                keep = err < max(2.5 * s, 0.02)
            mse = float(np.mean(err[keep] ** 2))
            if best is None or mse < best[0]:
                best = (mse, lag, cx, cy, rx[keep], ry[keep], int(keep.sum()))
        _, lag, cx, cy, rx, ry, n = best
        return GazeModel(self.user, yaw_ref, pitch_ref, cx.tolist(), cy.tolist(),
                         max(SIGMA_FLOOR, float(np.std(rx))), max(SIGMA_FLOOR, float(np.std(ry))),
                         float(lag), n)

    def add_check(self, target: Tuple[float, float], predicted: Tuple[float, float]) -> None:
        self.check.append((target, predicted))

    @property
    def check_error(self) -> Optional[float]:
        if not self.check:
            return None
        return float(np.mean([math.dist(a, b) for a, b in self.check]))
