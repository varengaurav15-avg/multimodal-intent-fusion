# PLACE: canvas_app/common/packet.py
"""The data each module passes along, defined once.

Coordinates:
  - "image" coordinates are normalised 0..1 over the camera frame (x right, y down).
  - "canvas" coordinates are normalised 0..1 over the canvas (x right, y down).
Fields that later modules fill in (head pose, words) are Optional / empty for now.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class PointingRay:
    origin: Tuple[float, float]      # index fingertip, image coordinates
    direction: Tuple[float, float]   # unit vector from index knuckle to fingertip (pixel space)


@dataclass
class HandState:
    landmarks: np.ndarray            # (21, 3): x, y normalised image coords, z relative depth
    handedness: str                  # "Right" or "Left", as seen by the user
    score: float                     # handedness / tracking confidence, 0..1
    ray: PointingRay
    cursor: Tuple[float, float]      # smoothed cursor, canvas coordinates 0..1


@dataclass
class WordEvent:
    word: str
    start: float                     # perf_counter seconds
    end: float


@dataclass
class FramePacket:
    timestamp: float                 # perf_counter seconds
    frame_index: int
    hands: List[HandState] = field(default_factory=list)  # every tracked hand, dominant first
    hand: Optional[HandState] = None     # primary hand (drives the cursor); same as hands[0]
    head_yaw: Optional[float] = None     # filled by the face module (degrees)
    head_pitch: Optional[float] = None
    gaze: Optional[Tuple[float, float]] = None  # calibrated head-direction point on the canvas, 0..1
    words: List[WordEvent] = field(default_factory=list)  # filled by the speech module
