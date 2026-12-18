"""Two open hands = hold the engine (17 Dec, Varun: "a gesture to zoom in and out and move left right").

Both hands raised and open, held STILL ~0.5 s: the user has "grabbed" the 3-D view.
  - pull the hands apart = zoom in, push them together = zoom out (like pinch-zoom on a phone)
  - move both hands left / right = turn the engine, up / down = tilt it (like dragging with a mouse)
  - close or drop either hand = let go.
Why still: on our recordings a relaxed resting hand reads as open 58% of the time and no hand-shape
measure (finger spread, thumb, height) separates it from a deliberate open palm; but hands that talk
keep moving, and a deliberate grab holds still first (like point-and-hold to lock).
Rule-based on landmarks, no trained class: the gesture vocabulary is frozen, and two open hands at
once is unlike every one-hand gesture. It only moves the camera (harmless, "home" undoes it); while
the view is held, the runtime ignores other gestures, so the moving hands don't fire one.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

ENGAGE_S = 0.5          # both hands open and still this long = grabbed
STILL_MAX = 0.035       # "still": each palm stays within this distance (image heights) while arming
RELEASE_S = 0.5         # a hand closed / dropped / gone this long = let go (18 Dec: 0.3 s = 2 frames
                        # on battery at ~8 fps: one missed frame let go of the engine)
GAP_S = 0.25            # while arming, a hand missed this long doesn't restart the hold
OPEN_KEEP = 0.5         # hysteresis: a hand that is open stays open until its probability < OPEN_KEEP x threshold
OPEN_SMOOTH = 0.5       # smoothing of each hand's open probability
OPEN_RATIO = 1.5        # fingertip-to-wrist / knuckle-to-wrist: extended above this
MIN_OPEN_FINGERS = 3    # of index, middle, ring, pinky
MAX_WRIST_Y = 0.85      # raised: wrist above this (image height fraction) to grab
HOLD_WRIST_Y = 0.97     # ... and to keep holding (moving the hands down to tilt must not let go)
MIN_APART = 1.6         # palms at least this many hand sizes apart (not hands clasped / crossed)
MAX_LEVEL_DIFF = 0.2    # palms at about the same height (image heights), as when holding a box
SMOOTH = 0.45           # exponential smoothing of hand positions (tracker jitter)
ZOOM_GAIN = 6.5         # zoom steps per e-fold of hand distance (2x apart ~ 4.5 steps)
TURN_GAIN = 420.0       # degrees per image width of sideways movement (18 Dec: 260 turned only 12-23 deg)
TILT_GAIN = 240.0       # degrees per image height of vertical movement
MIN_ZOOM, MIN_DEG = 0.06, 1.5   # smaller changes wait (no shaking from jitter)
SEND_EVERY_S = 1.0 / 15


def open_features(lm: np.ndarray, aspect: float = 1.0) -> np.ndarray:
    """(44,) features of one hand for the learned open-hand detector: the 20 joints in true image units,
    wrist at 0, wrist -> middle knuckle pointing up with length 1, pinky side fixed (mirror-invariant),
    then the 4 fingertip / knuckle distance ratios."""
    p = lm[:, :2].astype(np.float64) * np.array([aspect, 1.0])
    p = p - p[0]
    v = p[9]
    n = float(np.hypot(v[0], v[1])) or 1e-6
    c, s = -v[1] / n, v[0] / n                     # rotate v onto (0, -1)
    rot = np.array([[c, -s], [s, c]])
    q = (p @ rot.T) / n
    if q[17, 0] < q[5, 0]:                         # pinky on the right: mirror
        q[:, 0] *= -1
    d = np.hypot(q[:, 0], q[:, 1])
    ratios = [d[tip] / max(d[mcp], 1e-6) for tip, mcp in ((8, 5), (12, 9), (16, 13), (20, 17))]
    return np.concatenate([q[1:].ravel(), ratios]).astype(np.float32)


def mlp_prob(w: Dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    """The open-hand MLP (numpy, ~10 us per hand). X: (N, 44) features -> (N,) probability."""
    h = (np.atleast_2d(X) - w["mu"]) / w["sd"]
    i = 0
    while f"w{i}" in w:
        h = h @ w[f"w{i}"] + w[f"b{i}"]
        if f"w{i + 1}" in w:
            h = np.maximum(h, 0.0)
        i += 1
    return 1.0 / (1.0 + np.exp(-np.clip(h[:, 0], -50.0, 50.0)))


MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "grab" / "open_hand.npz"
_MODEL: Dict[str, Any] = {}


def open_model() -> Optional[Dict[str, np.ndarray]]:
    """The trained detector (train_open_hand.py), loaded once; None = use the finger rule."""
    if "w" not in _MODEL:
        try:
            z = np.load(MODEL_PATH)
            _MODEL["w"] = {k: z[k] for k in z.files}
        except Exception:  # noqa: BLE001 - not trained yet / unreadable: the rule
            _MODEL["w"] = None
    return _MODEL["w"]


def finger_open(lm: np.ndarray) -> int:
    """How many of index / middle / ring / pinky are extended."""
    w = lm[0, :2]
    d = lambda i: float(np.linalg.norm(lm[i, :2] - w))  # noqa: E731
    return sum(d(tip) > d(mcp) * OPEN_RATIO for tip, mcp in ((8, 5), (12, 9), (16, 13), (20, 17)))


def open_score(lm: np.ndarray, aspect: float = 4 / 3, use_model: bool = True) -> tuple:
    """(score, threshold): the trained detector's probability, else the share of extended fingers."""
    w = open_model() if use_model else None
    if w is not None:
        return float(mlp_prob(w, open_features(lm, aspect))[0]), float(w["threshold"])
    return finger_open(lm) / 4.0, MIN_OPEN_FINGERS / 4.0


def is_open_hand(lm: np.ndarray, aspect: float = 4 / 3, use_model: bool = True) -> bool:
    p, thr = open_score(lm, aspect, use_model)
    return p >= thr


def hand_size(lm: np.ndarray, aspect: float = 1.0) -> float:
    v = (lm[9, :2] - lm[0, :2]) * np.array([aspect, 1.0])
    return float(np.linalg.norm(v))


def palm_centre(lm: np.ndarray) -> np.ndarray:
    return lm[[0, 5, 9, 13, 17], :2].mean(axis=0)


@dataclass
class ViewMove:
    zoom: float = 0.0       # +closer / -further, in the UI's zoom steps
    rotate: float = 0.0     # degrees, as the view event (positive = the engine turns left)
    tilt: float = 0.0       # degrees, same sign as dragging the mouse up in the 3-D view


@dataclass
class GrabState:
    active: bool = False
    arming: float = 0.0                     # 0..1 while both hands are open, before it grabs
    started: Optional[float] = None
    total: Dict[str, float] = field(default_factory=lambda: {"zoom": 0.0, "rotate": 0.0, "tilt": 0.0})


class TwoHandGrab:
    def __init__(self) -> None:
        self.state = GrabState()
        self.last_active_t = -math.inf       # the runtime ignores gestures until a moment after this
        self._open_since: Optional[float] = None
        self._anchor: Optional[np.ndarray] = None   # both palm centres when arming started
        self._bad_since: Optional[float] = None
        self._prev: Optional[tuple] = None   # smoothed (distance, mid x, mid y)
        self._smooth: Optional[tuple] = None
        self._acc = ViewMove()
        self._last_send = -math.inf
        self._missing_since: Optional[float] = None
        self._open: Dict[str, tuple] = {}      # hand key -> (smoothed score, is open)

    def reset(self) -> None:
        self.__init__()

    def blocking(self, t: float, after_s: float = 0.8) -> bool:
        """True while the view is held and shortly after: gestures then are the hands moving the engine."""
        return self.state.active or t - self.last_active_t < after_s

    def _is_open(self, h: Any, i: int, aspect: float) -> bool:
        """Open with hysteresis: a smoothed score, a lower bar to stay open than to become open (one
        unsure frame of the detector must not let go of the engine)."""
        key = str(getattr(h, "handedness", "") or i).lower()
        p, thr = open_score(h.landmarks, aspect)
        prev = self._open.get(key)
        sp = p if prev is None else OPEN_SMOOTH * p + (1 - OPEN_SMOOTH) * prev[0]
        was = bool(prev and prev[1])
        now = sp >= OPEN_KEEP * thr if was else (sp >= thr or p >= thr)
        self._open[key] = (sp, now)
        return now

    def _pose(self, hands: Sequence[Any], aspect: float) -> Optional[tuple]:
        """(distance between the palms, mid x, mid y, palm centres) if both hands hold the engine.
        To grab they must also be raised, level and apart; once held, only open and in view (pushing the
        hands together zooms out, lowering them tilts: neither may let go)."""
        if len(hands) < 2:
            self._open.clear()
            return None
        a, b = hands[0].landmarks, hands[1].landmarks
        if not (self._is_open(hands[0], 0, aspect) and self._is_open(hands[1], 1, aspect)):
            return None
        held = self.state.active
        if max(a[0, 1], b[0, 1]) > (HOLD_WRIST_Y if held else MAX_WRIST_Y):
            return None
        ca, cb = palm_centre(a), palm_centre(b)
        scale = np.array([aspect, 1.0])
        dist = float(np.linalg.norm((ca - cb) * scale))
        size = max(1e-6, 0.5 * (hand_size(a, aspect) + hand_size(b, aspect)))
        if not held and (dist < MIN_APART * size or abs(float(ca[1] - cb[1])) > MAX_LEVEL_DIFF):
            return None
        mid = 0.5 * (ca + cb)
        left, right = sorted((ca, cb), key=lambda c: float(c[0]))
        return dist, float(mid[0]), float(mid[1]), np.concatenate([left, right]) * np.tile(scale, 2)

    def update(self, hands: Sequence[Any], t: float, aspect: float = 4 / 3) -> List[Dict[str, Any]]:
        """One camera frame. Returns events: {"kind": "start"}, {"kind": "move", zoom, rotate, tilt},
        {"kind": "end", totals}."""
        out: List[Dict[str, Any]] = []
        pose = self._pose(hands, aspect)
        st = self.state
        if not st.active:
            if pose is None:
                if self._missing_since is None:
                    self._missing_since = t
                if t - self._missing_since > GAP_S:            # a missed frame or two: keep the hold
                    self._open_since, self._anchor, st.arming = None, None, 0.0
                return out
            self._missing_since = None
            palms = pose[3]
            if (self._open_since is None or self._anchor is None
                    or float(np.max(np.abs(palms - self._anchor))) > STILL_MAX):
                self._open_since, self._anchor = t, palms      # moving: start the hold again
            st.arming = min(1.0, (t - self._open_since) / ENGAGE_S)
            if st.arming < 1.0:
                return out
            st.active, st.started, st.arming = True, t, 0.0
            self._missing_since = None
            st.total = {"zoom": 0.0, "rotate": 0.0, "tilt": 0.0}
            self._smooth = self._prev = pose[:3]
            self._acc, self._bad_since = ViewMove(), None
            self.last_active_t = t
            out.append({"kind": "start"})
            return out
        # held
        self.last_active_t = t
        if pose is None:
            if self._bad_since is None:
                self._bad_since = t
            if t - self._bad_since >= RELEASE_S:
                out.extend(self._flush(t, force=True))
                st.active, self._open_since, self._anchor = False, None, None
                out.append({"kind": "end", "seconds": round(t - (st.started or t), 2),
                            **{k: round(v, 2) for k, v in st.total.items()}})
            return out
        self._bad_since = None
        s = self._smooth or pose[:3]
        s = tuple(SMOOTH * p + (1 - SMOOTH) * q for p, q in zip(pose[:3], s))
        self._smooth = s
        prev = self._prev or s
        self._acc.zoom += ZOOM_GAIN * math.log(max(1e-6, s[0]) / max(1e-6, prev[0]))
        self._acc.rotate += -TURN_GAIN * (s[1] - prev[1])     # drag right: the engine follows the hands
        self._acc.tilt += -TILT_GAIN * (s[2] - prev[2])       # hands up: tilt as a mouse drag up does
        self._prev = s
        out.extend(self._flush(t))
        return out

    def _flush(self, t: float, force: bool = False) -> List[Dict[str, Any]]:
        a = self._acc
        big = abs(a.zoom) >= MIN_ZOOM or abs(a.rotate) >= MIN_DEG or abs(a.tilt) >= MIN_DEG
        if not big or (not force and t - self._last_send < SEND_EVERY_S):
            return []
        ev = {"kind": "move",
              "zoom": round(a.zoom, 3) if abs(a.zoom) >= MIN_ZOOM else 0.0,
              "rotate": round(a.rotate, 2) if abs(a.rotate) >= MIN_DEG else 0.0,
              "tilt": round(a.tilt, 2) if abs(a.tilt) >= MIN_DEG else 0.0}
        for k in ("zoom", "rotate", "tilt"):
            if ev[k]:
                self.state.total[k] += ev[k]
                setattr(a, k, 0.0)                  # sent; the rest keeps accumulating
        self._last_send = t
        return [ev]
