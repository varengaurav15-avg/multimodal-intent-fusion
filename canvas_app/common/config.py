
# PLACE: canvas_app/common/config.py
"""Tracking, camera and cursor settings in ONE place.

Every module reads its defaults from here. After running
    python -m canvas_app.profile_step3
the profiler prints the values to copy into this file.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class TrackingConfig:
    # ---- MediaPipe Hand Landmarker (Tasks API)
    hand_model_path: str = "models/hand_landmarker.task"
    face_model_path: str = "models/face_landmarker.task"
    # Camera mirrors frames (selfie view). The Tasks API labels hands for an un-mirrored
    # image, so HandTracker flips the labels back when this is True.
    frames_mirrored: bool = True
    max_hands: int = 2
    process_scale: float = 0.60
    detection_confidence: float = 0.6
    tracking_confidence: float = 0.5
    # Hand that drives the cursor when both hands are visible.
    # With one hand visible, that hand drives the cursor whichever it is.
    dominant_hand: str = "right"

    # ---- Camera
    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    camera_fps: int = 30
    threaded_camera: bool = True
    cv_threads: Optional[int] = None

    # ---- Cursor (One Euro filter)
    # The cursor follows the index-finger KNUCKLE, not the fingertip: the knuckle stays put when
    # the fingers curl into a gesture (loop, peace, fist), the fingertip jumped by ~10% of the
    # screen. Part of the camera image (x0, y0, x1, y1) is stretched over the whole screen: half
    # the image width, so the arm moves less to reach the edges (was 0.2-0.8 x 0.1-0.7).
    cursor_region: Tuple[float, float, float, float] = (
        0.25, 0.22, 0.75, 0.67
    )
    # each hand's region is shifted toward its own side (12 Dec trace: the raised left hand pointed with
    # its wrist at x 0.32-0.43, the right at 0.58-0.74), so either hand reaches the whole screen
    cursor_hand_shift: float = 0.1
    cursor_min_cutoff: float = 0.8      # lower: steadier when the hand is still
    cursor_beta: float = 0.08           # higher: less lag when the hand moves fast
    # "Hand raised in front of the body" for the intent gate. x widened from 0.2-0.8 on 11 Dec: live,
    # gestures made comfortably to the side were rejected as "hand outside the active area". y widened
    # from 0.7 to 0.85 on 12 Dec: swipes at 0.97-0.99 confidence made low in the frame were rejected too.
    intent_region: Tuple[float, float, float, float] = (
        0.05, 0.05, 0.95, 0.85
    )


TRACKING = TrackingConfig()


def apply_runtime_settings(cfg: TrackingConfig = TRACKING) -> None:
    """Apply process-wide settings before opening the camera."""
    if cfg.cv_threads is not None:
        import cv2

        cv2.setNumThreads(cfg.cv_threads)
