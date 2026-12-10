
# PLACE: canvas_app/common/camera.py
"""Cross-platform webcam helper with optional latest-frame threaded capture."""
from __future__ import annotations

import platform
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np


FramePacket = Tuple[np.ndarray, float, int]


def open_camera(
    index: int = 0,
    width: int = 640,
    height: int = 480,
    fps: int = 30,
) -> cv2.VideoCapture:
    """Open the webcam using the appropriate OS backend."""
    system = platform.system()

    if system == "Windows":
        # Media Foundation first: on the demo laptop DirectShow delivers only ~16 fps
        # (raw YUY2) while MSMF gives the full 30 fps. DirectShow stays as the fallback.
        for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW):
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                cap.set(cv2.CAP_PROP_FPS, fps)
                ok, _ = cap.read()
                if ok:
                    return cap
            cap.release()
        raise RuntimeError(
            "Could not open the camera. Check Windows Settings > Privacy > Camera "
            "and close other apps using it."
        )
    elif system == "Darwin":
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    else:
        cap = cv2.VideoCapture(index)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            "Could not open the camera. Check camera permission "
            "(macOS: System Settings > Privacy & Security > Camera; "
            "Windows: Settings > Privacy > Camera) and close other apps using it."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    return cap


class Camera:
    """Webcam returning mirrored frames, timestamps and frame indices.

    read() returns (frame_bgr, timestamp_seconds, frame_index), or None.

    Threaded mode maintains only the latest captured frame. Older,
    unconsumed frames are discarded instead of building a queue.
    """

    def __init__(
        self,
        index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        mirror: bool = True,
        threaded: bool = False,
    ) -> None:
        self._cap = open_camera(index, width, height, fps)
        self.mirror = mirror
        self.threaded = threaded

        self._frame_index = 0
        self._latest: Optional[FramePacket] = None
        self._last_returned_index = -1

        self._stop_event = threading.Event()
        self._condition = threading.Condition()
        self._thread: Optional[threading.Thread] = None
        self._released = False

        if self.threaded:
            self._thread = threading.Thread(
                target=self._capture_loop,
                name="webcam-capture",
                daemon=True,
            )
            self._thread.start()

    @property
    def size(self) -> Tuple[int, int]:
        """Actual (width, height) reported by the camera."""
        return (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    def _prepare_frame(self, frame: np.ndarray) -> FramePacket:
        timestamp = time.perf_counter()

        if self.mirror:
            frame = cv2.flip(frame, 1)

        index = self._frame_index
        self._frame_index += 1

        return frame, timestamp, index

    def _capture_loop(self) -> None:
        """Continuously capture and publish the newest frame."""
        while not self._stop_event.is_set():
            ok, frame = self._cap.read()

            if not ok or frame is None:
                self._stop_event.wait(0.01)
                continue

            packet = self._prepare_frame(frame)

            with self._condition:
                self._latest = packet
                self._condition.notify_all()

    def read(self) -> Optional[FramePacket]:
        """Return the next fresh frame, waiting briefly in threaded mode."""
        if not self.threaded:
            if self._released:
                return None

            ok, frame = self._cap.read()

            if not ok or frame is None:
                return None

            return self._prepare_frame(frame)

        with self._condition:
            available = self._condition.wait_for(
                lambda: (
                    self._released
                    or (
                        self._latest is not None
                        and self._latest[2] > self._last_returned_index
                    )
                ),
                timeout=1.0,
            )

            if not available or self._released:
                return None

            packet = self._latest
            if packet is None:
                return None

            self._last_returned_index = packet[2]
            return packet

    def latest(self, after_index: int, timeout: float = 0.5) -> Optional[FramePacket]:
        """Threaded mode: the newest frame with index > after_index, for a second consumer
        (the live video preview). Does not affect what read() returns."""
        if not self.threaded:
            return None
        with self._condition:
            self._condition.wait_for(
                lambda: self._released or (self._latest is not None and self._latest[2] > after_index),
                timeout=timeout,
            )
            if self._released or self._latest is None or self._latest[2] <= after_index:
                return None
            return self._latest

    def release(self) -> None:
        """Stop capture and release camera resources."""
        if self._released:
            return

        self._released = True
        self._stop_event.set()

        with self._condition:
            self._condition.notify_all()

        if self._thread is not None:
            self._thread.join(timeout=2.0)

        # Release even if a backend is still blocked in read().
        self._cap.release()

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def __enter__(self) -> "Camera":
        return self

    def __exit__(self, *exc) -> None:
        self.release()
