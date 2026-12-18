# PLACE: canvas_app/perception/hands.py
"""Hand tracking: MediaPipe Hand Landmarker (Tasks API) -> pointing ray -> smoothed canvas cursor.

Uses the MediaPipe Tasks API (mediapipe >= 0.10.30 no longer ships mp.solutions).
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from canvas_app.common.config import TRACKING
from canvas_app.common.packet import HandState, PointingRay
from canvas_app.common.vocabulary import HANDS

INDEX_MCP, INDEX_TIP = 5, 8  # MediaPipe landmark indices


class OneEuroFilter:
    """Smooths a signal: heavy smoothing when still (no jitter), light when fast (no lag)."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.01, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x_prev: Optional[float] = None
        self._dx_prev = 0.0
        self._t_prev: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, t: float) -> float:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev, self._t_prev = x, t
            return x
        dt = max(t - self._t_prev, 1e-3)
        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev, self._dx_prev, self._t_prev = x_hat, dx_hat, t
        return x_hat


class CursorMapper:
    """Maps the fingertip in the camera image to the canvas.

    Only the central 'active region' of the camera image is used, so you never
    have to reach the edges of the frame to reach the edges of the canvas.
    region = (x0, y0, x1, y1) in image coordinates.
    Defaults come from canvas_app/common/config.py.
    """

    REF = 1000.0  # filters work on a 0..1000 scale so their parameters are easy to tune

    def __init__(self, region: Optional[Tuple[float, float, float, float]] = None,
                 min_cutoff: Optional[float] = None, beta: Optional[float] = None) -> None:
        cfg = TRACKING
        self.region = cfg.cursor_region if region is None else region
        self.smooth = True
        mc = cfg.cursor_min_cutoff if min_cutoff is None else min_cutoff
        b = cfg.cursor_beta if beta is None else beta
        self._fx = OneEuroFilter(mc, b)
        self._fy = OneEuroFilter(mc, b)
        self.precision = True
        self._raw: Optional[Tuple[float, float]] = None   # last absolute (smoothed) position
        self._out: Optional[Tuple[float, float]] = None   # last cursor position given out
        self._t: Optional[float] = None

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()
        self._raw = self._out = self._t = None

    def _precise(self, cx: float, cy: float, t: float) -> Tuple[float, float]:
        """Speed-dependent gain: slow movement = fine steps, fast = full movement and back onto the finger."""
        cfg = TRACKING
        if self._raw is None or self._out is None or self._t is None or not 0.0 < t - self._t <= 0.3:
            self._raw, self._out, self._t = (cx, cy), (cx, cy), t      # new hand / after a gap: absolute
            return cx, cy
        dt = t - self._t
        dx, dy = cx - self._raw[0], cy - self._raw[1]
        speed = math.hypot(dx, dy) / dt
        lo, hi, g0 = cfg.cursor_slow_speed, cfg.cursor_fast_speed, cfg.cursor_precision_gain
        f = min(max((speed - lo) / max(hi - lo, 1e-6), 0.0), 1.0)      # 0 slow .. 1 fast
        g = g0 + (1.0 - g0) * f
        ox, oy = self._out[0] + g * dx, self._out[1] + g * dy
        ox, oy = ox + 0.25 * f * (cx - ox), oy + 0.25 * f * (cy - oy)  # fast: back onto the finger
        off = math.hypot(cx - ox, cy - oy)
        if off > cfg.cursor_max_offset:                                 # never far from the finger
            k = cfg.cursor_max_offset / off
            ox, oy = cx - (cx - ox) * k, cy - (cy - oy) * k
        ox, oy = min(max(ox, 0.0), 1.0), min(max(oy, 0.0), 1.0)
        self._raw, self._out, self._t = (cx, cy), (ox, oy), t
        return ox, oy

    def update(self, x: float, y: float, t: float) -> Tuple[float, float]:
        x0, y0, x1, y1 = self.region
        cx = min(max((x - x0) / (x1 - x0), 0.0), 1.0)
        cy = min(max((y - y0) / (y1 - y0), 0.0), 1.0)
        if self.smooth:
            cx = self._fx(cx * self.REF, t) / self.REF
            cy = self._fy(cy * self.REF, t) / self.REF
        if self.precision:
            cx, cy = self._precise(cx, cy, t)
        return cx, cy


def compute_pointing_ray(points: np.ndarray, frame_w: int, frame_h: int) -> PointingRay:
    """Ray from the index knuckle through the index fingertip.

    The direction is computed in pixel space, so it is not distorted by the
    4:3 shape of the image.
    """
    tip = points[INDEX_TIP]
    base = points[INDEX_MCP]
    dx = float(tip[0] - base[0]) * frame_w
    dy = float(tip[1] - base[1]) * frame_h
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        direction = (0.0, -1.0)
    else:
        direction = (dx / norm, dy / norm)
    return PointingRay(origin=(float(tip[0]), float(tip[1])), direction=direction)


ACTIVE_SWITCH_S = 0.25      # the other hand must be clearly more active this long to take the cursor
ACTIVE_MARGIN = 0.06        # ... by this much (image heights; pointing counts as 0.12 higher)


def is_pointing(lm: np.ndarray) -> bool:
    """Index finger extended, middle/ring/pinky curled (distances from the wrist)."""
    w = lm[0, :2]
    d = lambda i: float(np.linalg.norm(lm[i, :2] - w))  # noqa: E731
    index_out = d(8) > d(6) * 1.15
    others_in = sum(d(tip) < d(pip) * 1.05 for tip, pip in ((12, 10), (16, 14), (20, 18))) >= 2
    return index_out and others_in


def hand_activity(state: "HandState") -> float:
    """Higher = more likely the hand in use: raised (small wrist y) and pointing."""
    lm = state.landmarks
    return -float(lm[0, 1]) + (0.12 if is_pointing(lm) else 0.0)


class HandTracker:
    """Tracks both hands with the MediaPipe Hand Landmarker and returns a list of HandState.

    Handedness: the Tasks API labels hands as if the image were NOT mirrored, and a
    mirrored image inverts its labels. Camera mirrors every frame (selfie view), so with
    frames_mirrored=True (config default) the labels are flipped back here. Result: the
    "Right" hand is always the user's own right hand.

    Each hand has its own cursor filter and its own active region (shifted toward its own side of the
    body, config.cursor_hand_shift). The returned list is ordered with the primary hand first: the
    ACTIVE hand, i.e. the one raised higher or pointing (see order_active); the dominant hand
    (config.dominant_hand) only breaks ties. 12 Dec log: with a fixed dominant right hand the cursor
    followed the user's resting right hand (wrist at 75% of the frame height) while the raised left
    hand pointed and drew the gestures.

    After every process() call:
      self.timings   milliseconds spent in 'prep', 'mediapipe' and 'post'
      self.primary   the primary HandState, or None when no hand is visible
    """

    def __init__(self, model_path: Optional[str] = None, max_hands: Optional[int] = None,
                 process_scale: Optional[float] = None, detection_confidence: Optional[float] = None,
                 tracking_confidence: Optional[float] = None, frames_mirrored: Optional[bool] = None,
                 dominant_hand: Optional[str] = None) -> None:
        cfg = TRACKING
        self.max_hands = cfg.max_hands if max_hands is None else max_hands
        self.process_scale = cfg.process_scale if process_scale is None else process_scale
        det = cfg.detection_confidence if detection_confidence is None else detection_confidence
        trk = cfg.tracking_confidence if tracking_confidence is None else tracking_confidence
        self.frames_mirrored = cfg.frames_mirrored if frames_mirrored is None else frames_mirrored

        self.dominant = (cfg.dominant_hand if dominant_hand is None else dominant_hand).lower()
        if self.dominant not in HANDS:
            raise ValueError(f"dominant_hand must be one of {HANDS}, got {self.dominant!r}")

        if model_path is None:
            model_path = str(Path(__file__).resolve().parents[2] / cfg.hand_model_path)
        if not Path(model_path).is_file():
            raise FileNotFoundError(
                f"Hand Landmarker model not found: {model_path} (run setup.bat to download it)")

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=self.max_hands,
            min_hand_detection_confidence=det,
            min_hand_presence_confidence=det,
            min_tracking_confidence=trk,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self._last_ts_ms = -1
        shift = cfg.cursor_hand_shift
        x0, y0, x1, y1 = cfg.cursor_region
        self.cursors: Dict[str, CursorMapper] = {
            hand: CursorMapper(region=(x0 + d, y0, x1 + d, y1))
            for hand, d in (("left", -shift), ("right", shift))}
        self._active: Optional[str] = None
        self._switch_since: Optional[float] = None
        self.timings: Dict[str, float] = {"prep": 0.0, "mediapipe": 0.0, "post": 0.0}
        self.primary: Optional[HandState] = None

    @property
    def cursor(self) -> CursorMapper:
        """Cursor mapper of the dominant hand (its region is shared by both hands)."""
        return self.cursors[self.dominant]

    def set_smoothing(self, on: bool) -> None:
        for mapper in self.cursors.values():
            mapper.smooth = on
            mapper.reset()

    @staticmethod
    def assign_labels(detections: List[Tuple[np.ndarray, str, float]]
                      ) -> List[Tuple[np.ndarray, str, float]]:
        """Make sure two hands never share a label.

        The model sometimes calls both hands "right" (or both "left"). In the mirrored
        view the user's right hand is on the right of the image, so in that case the hand
        whose wrist is further right is labelled "right".
        """
        detections = sorted(detections, key=lambda d: d[2], reverse=True)[:2]
        if len(detections) == 2 and detections[0][1] == detections[1][1]:
            by_x = sorted(detections, key=lambda d: float(d[0][0][0]))  # wrist x
            detections = [(by_x[0][0], "left", by_x[0][2]), (by_x[1][0], "right", by_x[1][2])]
        return detections

    def _timestamp_ms(self, timestamp: float) -> int:
        """VIDEO mode needs strictly increasing integer timestamps."""
        ts = max(int(timestamp * 1000), self._last_ts_ms + 1)
        self._last_ts_ms = ts
        return ts

    def process(self, frame_bgr: np.ndarray, timestamp: float) -> List[HandState]:
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        src = frame_bgr
        if self.process_scale < 0.999:
            src = cv2.resize(frame_bgr, None, fx=self.process_scale, fy=self.process_scale,
                             interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(cv2.cvtColor(src, cv2.COLOR_BGR2RGB))
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        t1 = time.perf_counter()

        result = self._landmarker.detect_for_video(image, self._timestamp_ms(timestamp))
        t2 = time.perf_counter()

        detections: List[Tuple[np.ndarray, str, float]] = []
        for landmarks, handed in zip(result.hand_landmarks or [], result.handedness or []):
            label = handed[0].category_name.lower()
            if self.frames_mirrored:
                label = "left" if label == "right" else "right"
            score = float(handed[0].score)
            points = np.array([[p.x, p.y, p.z] for p in landmarks], dtype=np.float32)
            detections.append((points, label, score))

        states: List[HandState] = []
        for points, label, score in self.assign_labels(detections):
            ray = compute_pointing_ray(points, w, h)  # original frame size: same aspect as the copy
            # knuckle, not fingertip: changing hand shape must not move the cursor
            anchor = points[INDEX_MCP]
            cursor = self.cursors[label].update(float(anchor[0]), float(anchor[1]), timestamp)
            states.append(HandState(landmarks=points, handedness=label.capitalize(), score=score,
                                    ray=ray, cursor=cursor))

        seen = {state.handedness.lower() for state in states}
        for hand, mapper in self.cursors.items():
            if hand not in seen:
                mapper.reset()

        states = self.order_active(states, timestamp)
        self.primary = states[0] if states else None
        t3 = time.perf_counter()

        self.timings = {"prep": (t1 - t0) * 1000.0, "mediapipe": (t2 - t1) * 1000.0,
                        "post": (t3 - t2) * 1000.0}
        return states

    def order_active(self, states: List[HandState], t: float) -> List[HandState]:
        """Primary (cursor) hand first: the one in use. The other hand takes over only when it is
        clearly more active (raised higher by ACTIVE_MARGIN, or pointing) for ACTIVE_SWITCH_S."""
        if not states:
            self._active, self._switch_since = None, None
            return states
        by = {st.handedness.lower(): st for st in states}
        if self._active not in by:
            ranked = sorted(states, key=lambda st: (-hand_activity(st), st.handedness.lower() != self.dominant))
            self._active, self._switch_since = ranked[0].handedness.lower(), None
        elif len(states) == 2:
            other = next(st for st in states if st.handedness.lower() != self._active)
            if hand_activity(other) - hand_activity(by[self._active]) > ACTIVE_MARGIN:
                if self._switch_since is None:
                    self._switch_since = t
                elif t - self._switch_since >= ACTIVE_SWITCH_S:
                    self._active, self._switch_since = other.handedness.lower(), None
            else:
                self._switch_since = None
        return sorted(states, key=lambda st: st.handedness.lower() != self._active)

    def close(self) -> None:
        self._landmarker.close()


# Hand skeleton edges for drawing (index pairs), from the Tasks API.
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    (c.start, c.end) for c in mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
]
