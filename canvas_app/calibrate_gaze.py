"""Per-user gaze calibration tool.

Run from the project folder:
    python -m canvas_app.calibrate_gaze --user varun

Steps:
  1. Sit centred in front of the laptop, about an arm's length away.
  2. For each dot (centre, right edge, bottom edge): turn your head to face the dot,
     hold still, press SPACE. One second of head angles is recorded.
  3. Check screen: a cyan dot follows your head. Face each yellow check target and press
     SPACE to measure the error. Press S to save, R to redo, Q to quit without saving.

The calibration is saved to data/calibration/<user>.json and loaded by the demo.
"""
from __future__ import annotations

import argparse
import math
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from canvas_app.common.camera import Camera
from canvas_app.common.config import TRACKING
from canvas_app.perception.face import FaceTracker
from canvas_app.perception.gaze import (TARGETS, GazeCalibration, GazeMapper, TargetSample,
                                        summarise_samples)

W, H = 1280, 720
SAMPLE_SECONDS = 1.0
CHECK_POINTS = [(0.15, 0.15), (0.85, 0.15), (0.5, 0.5), (0.15, 0.85), (0.85, 0.85)]
WINDOW = "Gaze calibration"


def text(img, msg, y, scale=0.8, color=(255, 255, 255)):
    size = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0]
    cv2.putText(img, msg, ((W - size[0]) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def to_px(p: Tuple[float, float]) -> Tuple[int, int]:
    # Keep edge targets fully visible: map 0..1 to a 40 px inset.
    return int(40 + p[0] * (W - 80)), int(40 + p[1] * (H - 80))


def draw_pip(canvas, frame, face_ok: bool):
    pip = cv2.resize(frame, (256, 144))
    cv2.rectangle(pip, (0, 0), (255, 143), (0, 255, 0) if face_ok else (0, 0, 255), 2)
    canvas[H - 154:H - 10, W - 266:W - 10] = pip


def collect_target(cam, face, name: str) -> Optional[TargetSample]:
    """Show one target; on SPACE record SAMPLE_SECONDS of head angles."""
    message = "Turn your head to face the dot, hold still, press SPACE"
    while True:
        item = cam.read()
        if item is None:
            continue
        frame, ts, _ = item
        face.process(frame, ts)
        canvas = np.full((H, W, 3), 25, np.uint8)
        cv2.circle(canvas, to_px(TARGETS[name]), 18, (0, 220, 255), -1)
        cv2.circle(canvas, to_px(TARGETS[name]), 30, (0, 220, 255), 2)
        text(canvas, f"Target: {name}", 60)
        text(canvas, message, 100, 0.7, (200, 200, 200))
        draw_pip(canvas, frame, face.raw_yaw is not None)
        cv2.imshow(WINDOW, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            return None
        if key != ord(" "):
            continue

        angles: List[Optional[Tuple[float, float]]] = []
        t_end = time.perf_counter() + SAMPLE_SECONDS
        while time.perf_counter() < t_end:
            item = cam.read()
            if item is None:
                continue
            frame, ts, _ = item
            face.process(frame, ts)
            angles.append(None if face.raw_yaw is None else (face.raw_yaw, face.raw_pitch))
            canvas = np.full((H, W, 3), 25, np.uint8)
            cv2.circle(canvas, to_px(TARGETS[name]), 18, (0, 255, 0), -1)
            text(canvas, "Recording... hold still", 60, 0.8, (0, 255, 0))
            draw_pip(canvas, frame, face.raw_yaw is not None)
            cv2.imshow(WINDOW, canvas)
            cv2.waitKey(1)
        sample, problem = summarise_samples(angles)
        if sample is not None:
            return sample
        message = problem + " (SPACE to retry)"


def check_screen(cam, face, cal: GazeCalibration) -> str:
    """Live check of the calibration. Returns 's' (save), 'r' (redo) or 'q' (quit)."""
    mapper = GazeMapper(cal)
    errors: List[float] = []
    idx = 0
    while True:
        item = cam.read()
        if item is None:
            continue
        frame, ts, _ = item
        face.process(frame, ts)
        point = mapper.update(face.raw_yaw, face.raw_pitch, ts)
        canvas = np.full((H, W, 3), 25, np.uint8)
        target = CHECK_POINTS[idx % len(CHECK_POINTS)]
        cv2.circle(canvas, to_px(target), 16, (0, 220, 255), 2)
        if point is not None:
            sx, sy = int(cal.sigma_x * (W - 80)), int(cal.sigma_y * (H - 80))
            cv2.ellipse(canvas, to_px(point), (max(sx, 4), max(sy, 4)), 0, 0, 360, (255, 200, 0), 1)
            cv2.circle(canvas, to_px(point), 10, (255, 255, 0), -1)
        text(canvas, "Face the yellow ring, press SPACE to measure.  S save | R redo | Q quit", 40, 0.65)
        if errors:
            mean_err = float(np.mean(errors))
            text(canvas, f"Checks: {len(errors)}  mean error: {mean_err * 100:.1f}% of screen", 80, 0.7,
                 (0, 255, 0) if mean_err < 0.12 else (0, 165, 255))
        draw_pip(canvas, frame, point is not None)
        cv2.imshow(WINDOW, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" ") and point is not None:
            errors.append(math.dist(point, target))
            idx += 1
        elif key in (ord("s"), ord("r"), ord("q")):
            if key == ord("s") and errors:
                print(f"Check error: mean {np.mean(errors) * 100:.1f}% of screen over {len(errors)} points")
            return chr(key)


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-user head-direction (gaze) calibration")
    parser.add_argument("--user", required=True, help="participant id, e.g. varun or P03")
    args = parser.parse_args()

    face = FaceTracker(dead_zone_degrees=0.0)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, W, H)
    try:
        with Camera(index=TRACKING.camera_index, width=TRACKING.camera_width,
                    height=TRACKING.camera_height, fps=TRACKING.camera_fps,
                    threaded=TRACKING.threaded_camera) as cam:
            while True:
                samples: Dict[str, TargetSample] = {}
                for name in TARGETS:
                    sample = collect_target(cam, face, name)
                    if sample is None:
                        print("Calibration cancelled.")
                        return
                    samples[name] = sample
                try:
                    cal = GazeCalibration.from_samples(args.user, samples)
                except ValueError as exc:
                    print(f"Calibration rejected: {exc} Starting again.")
                    continue
                choice = check_screen(cam, face, cal)
                if choice == "s":
                    path = cal.save()
                    print(f"Saved {path}  (sigma x={cal.sigma_x:.3f}, y={cal.sigma_y:.3f})")
                    return
                if choice == "q":
                    print("Quit without saving.")
                    return
    finally:
        face.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
