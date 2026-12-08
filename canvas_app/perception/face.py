
"""Face tracking using MediaPipe Face Landmarker.

Estimates head yaw and pitch from the facial transformation matrix.
Angles are approximate head orientation, not eye-gaze angles.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, Tuple

import mediapipe as mp
import numpy as np

from canvas_app.common.config import TRACKING


class FaceTracker:
    """Estimate calibrated head yaw and pitch in degrees."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        detection_confidence: float = 0.5,
        tracking_confidence: float = 0.5,
        dead_zone_degrees: float = 5.0,
    ) -> None:
        if model_path is None:
            project_root = Path(__file__).resolve().parents[2]
            model_path = str(project_root / TRACKING.face_model_path)

        if not Path(model_path).is_file():
            raise FileNotFoundError(
                f"Face Landmarker model not found: {model_path}"
            )

        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=model_path
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=detection_confidence,
            min_face_presence_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
            output_facial_transformation_matrixes=True,
            output_face_blendshapes=True,
        )

        self._landmarker = (
            mp.tasks.vision.FaceLandmarker.create_from_options(options)
        )

        self.timings = {
            "prep": 0.0,
            "mediapipe": 0.0,
            "pose": 0.0,
        }

        self.detected = False
        # Raw head angles (degrees) from the last frame: no neutral offset, no dead zone.
        # Gaze calibration (perception/gaze.py) works on these.
        self.raw_yaw: Optional[float] = None
        self.raw_pitch: Optional[float] = None
        # Last frame's face landmarks (478, 3) normalised image coords, and blendshape scores
        # (e.g. eyeBlinkLeft). Used by Face ID (alignment, liveness) and the UI.
        self.landmarks: Optional[np.ndarray] = None
        self.blendshapes: dict = {}
        self._neutral_yaw: Optional[float] = None
        self._neutral_pitch: Optional[float] = None
        self.dead_zone_degrees = float(dead_zone_degrees)
        self._last_timestamp_ms = -1

    @staticmethod
    def _extract_angles(
        transformation_matrix: np.ndarray,
    ) -> Tuple[float, float]:
        """Extract approximate yaw and pitch from the rotation matrix."""
        rotation = transformation_matrix[:3, :3]

        yaw = np.degrees(
            np.arctan2(rotation[0, 2], rotation[2, 2])
        )

        pitch = np.degrees(
            np.arctan2(
                -rotation[1, 2],
                np.sqrt(
                    rotation[0, 2] ** 2 + rotation[2, 2] ** 2
                ),
            )
        )

        return float(yaw), float(pitch)

    @staticmethod
    def _angle_difference(angle: float, reference: float) -> float:
        """Return the shortest signed angular difference."""
        return (angle - reference + 180.0) % 360.0 - 180.0

    def calibrate_neutral(self, yaw: float, pitch: float) -> None:
        """Set the current raw orientation as the neutral reference."""
        self._neutral_yaw = float(yaw)
        self._neutral_pitch = float(pitch)

    def process(
        self,
        frame_bgr: np.ndarray,
        timestamp: Optional[float] = None,
    ) -> Tuple[Optional[float], Optional[float]]:
        """Process one BGR frame and return calibrated yaw and pitch."""
        t0 = time.perf_counter()

        rgb = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=__import__("cv2").cvtColor(
                frame_bgr, __import__("cv2").COLOR_BGR2RGB
            ),
        )

        t1 = time.perf_counter()

        if timestamp is None:
            timestamp_ms = int(time.monotonic() * 1000)
        else:
            timestamp_ms = int(timestamp * 1000)

        # VIDEO mode requires strictly increasing timestamps.
        timestamp_ms = max(
            timestamp_ms,
            self._last_timestamp_ms + 1,
        )
        self._last_timestamp_ms = timestamp_ms

        result = self._landmarker.detect_for_video(
            rgb,
            timestamp_ms,
        )

        t2 = time.perf_counter()

        matrices = result.facial_transformation_matrixes
        self.detected = bool(matrices)

        if not self.detected:
            self.raw_yaw = self.raw_pitch = None
            self.landmarks = None
            self.blendshapes = {}
            self.timings = {
                "prep": (t1 - t0) * 1000,
                "mediapipe": (t2 - t1) * 1000,
                "pose": 0.0,
            }
            return None, None

        matrix = np.asarray(matrices[0], dtype=np.float64)
        if result.face_landmarks:
            self.landmarks = np.array([[p.x, p.y, p.z] for p in result.face_landmarks[0]], dtype=np.float32)
        if result.face_blendshapes:
            self.blendshapes = {c.category_name: float(c.score) for c in result.face_blendshapes[0]}

        raw_yaw, raw_pitch = self._extract_angles(matrix)
        self.raw_yaw, self.raw_pitch = raw_yaw, raw_pitch

        if self._neutral_yaw is not None:
            yaw = self._angle_difference(
                raw_yaw, self._neutral_yaw
            )
            pitch = self._angle_difference(
                raw_pitch, self._neutral_pitch
            )
        else:
            yaw = raw_yaw
            pitch = raw_pitch

        if abs(yaw) < self.dead_zone_degrees:
            yaw = 0.0

        if abs(pitch) < self.dead_zone_degrees:
            pitch = 0.0

        t3 = time.perf_counter()

        self.timings = {
            "prep": (t1 - t0) * 1000,
            "mediapipe": (t2 - t1) * 1000,
            "pose": (t3 - t2) * 1000,
        }

        return float(yaw), float(pitch)

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._landmarker.close()
