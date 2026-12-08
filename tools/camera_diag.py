"""Camera diagnostic: brightness, raw FPS, and tracker detections over 5 seconds. Saves no images.

    python tools/camera_diag.py
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from canvas_app.common.camera import Camera                      # noqa: E402
from canvas_app.common.config import TRACKING                    # noqa: E402
from canvas_app.perception.face import FaceTracker               # noqa: E402
from canvas_app.perception.hands import HandTracker              # noqa: E402


def main(seconds: float = 5.0) -> None:
    hands, face = HandTracker(), FaceTracker()
    n = hand_n = face_n = 0
    bright, contrast, raw_idx = [], [], []
    with Camera(index=TRACKING.camera_index, width=TRACKING.camera_width, height=TRACKING.camera_height,
                fps=TRACKING.camera_fps, threaded=True) as cam:
        print("camera size:", cam.size)
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            item = cam.read()
            if item is None:
                continue
            frame, ts, idx = item
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            bright.append(float(gray.mean())); contrast.append(float(gray.std())); raw_idx.append(idx)
            hand_n += bool(hands.process(frame, ts))
            face_n += face.process(frame, ts)[0] is not None
            n += 1
    hands.close(); face.close()
    camera_fps = (raw_idx[-1] - raw_idx[0]) / seconds if len(raw_idx) > 1 else 0
    print(f"processed frames: {n} ({n / seconds:.1f} FPS)   camera delivered: {camera_fps:.1f} FPS")
    print(f"brightness mean {np.mean(bright):.1f} (0-255)   contrast {np.mean(contrast):.1f}")
    print(f"hand frames {hand_n}/{n}   face frames {face_n}/{n}")
    if np.mean(bright) < 8 and np.mean(contrast) < 4:
        print("DIAGNOSIS: frames are black - camera is switched off (MSI camera key / privacy shutter) or blocked")
    elif np.mean(bright) < 60:
        print("DIAGNOSIS: picture is dark - add light in front of you; webcams drop FPS in low light")


if __name__ == "__main__":
    main()
