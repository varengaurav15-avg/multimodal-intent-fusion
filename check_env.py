"""Phase 0 environment check. Runs on Windows and macOS.

Usage (from the project folder, with the virtual environment active):
    python check_env.py

It checks: Python version, packages, camera, MediaPipe hands + face,
frame rate, PyTorch, microphone, and the Vosk model folder.
Every check runs even if an earlier one fails, so you see all problems at once.
"""
import platform
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
VOSK_MODEL_DIR = PROJECT_ROOT / "models" / "vosk-model-small-en-us-0.15"
MODEL_FILES = [PROJECT_ROOT / "models" / "hand_landmarker.task",
               PROJECT_ROOT / "models" / "face_landmarker.task"]

results = []


def report(name, passed, detail=""):
    tag = "[ OK ]" if passed else "[FAIL]"
    print(f"{tag} {name}" + (f" - {detail}" if detail else ""))
    results.append(passed)


def open_camera(index=0):
    """Open the webcam with the best backend for this operating system."""
    import cv2

    system = platform.system()
    if system == "Windows":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    elif system == "Darwin":
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    else:
        cap = cv2.VideoCapture(index)
    return cap


def check_python():
    v = sys.version_info
    good = (3, 10) <= (v.major, v.minor) <= (3, 12)
    detail = f"{platform.python_version()} on {platform.system()} {platform.machine()}"
    if not good:
        detail += " (use Python 3.10, 3.11 or 3.12)"
    report("Python version", good, detail)


def check_imports():
    for module in ["numpy", "cv2", "mediapipe", "torch", "sklearn", "pandas",
                   "matplotlib", "vosk", "sounddevice"]:
        try:
            mod = __import__(module)
            report(f"import {module}", True, getattr(mod, "__version__", ""))
        except Exception as exc:  # noqa: BLE001
            report(f"import {module}", False, str(exc))


def check_camera_and_mediapipe():
    """Runs the project's own hand and face trackers (MediaPipe Tasks API) on the webcam."""
    try:
        import cv2
        sys.path.insert(0, str(PROJECT_ROOT))
        from canvas_app.perception.face import FaceTracker
        from canvas_app.perception.hands import HAND_CONNECTIONS, HandTracker
    except Exception as exc:  # noqa: BLE001
        report("camera + mediapipe", False, f"import failed: {exc}")
        return

    cap = open_camera(0)
    if not cap.isOpened():
        report("camera opens", False,
               "Check camera permission (Windows: Settings > Privacy > Camera; "
               "macOS: System Settings > Privacy & Security > Camera) and close other apps using it.")
        return
    report("camera opens", True)

    try:
        hands = HandTracker()
        face = FaceTracker()
    except Exception as exc:  # noqa: BLE001
        cap.release()
        report("mediapipe hand + face landmarkers start", False, str(exc))
        return
    report("mediapipe hand + face landmarkers start", True)

    print("      Showing a 3-second preview. Hold up a hand. Press q to stop early.")
    frames, hand_frames, face_frames = 0, 0, 0
    start = time.time()
    while time.time() - start < 3.0:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        now = time.perf_counter()
        states = hands.process(frame, now)
        yaw, _pitch = face.process(frame, now)
        frames += 1
        h, w = frame.shape[:2]
        if states:
            hand_frames += 1
            for state in states:
                pts = [(int(x * w), int(y * h)) for x, y, _ in state.landmarks]
                for i, j in HAND_CONNECTIONS:
                    cv2.line(frame, pts[i], pts[j], (255, 255, 255), 2)
        if yaw is not None:
            face_frames += 1
        cv2.imshow("check_env (press q)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    elapsed = max(time.time() - start, 1e-6)
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    face.close()

    fps = frames / elapsed
    report("frame rate (target 20+ FPS)", fps >= 20, f"{fps:.1f} FPS with hands + face running")
    report("hand detected at least once", hand_frames > 0, f"{hand_frames}/{frames} frames")
    report("face detected at least once", face_frames > 0, f"{face_frames}/{frames} frames")


def check_torch():
    try:
        import torch

        device = "cpu"
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        report("torch runs", True, f"{torch.__version__}, device available: {device}")
    except Exception as exc:  # noqa: BLE001
        report("torch runs", False, str(exc))



def check_microphone():
    try:
        import numpy as np
        import sounddevice as sd

        default_in = sd.default.device[0]
        info = sd.query_devices(default_in, "input")

        print("      Recording 1 second. Say something.")
        audio = sd.rec(
            int(16000 * 1.0),
            samplerate=16000,
            channels=1,
            dtype="int16"
        )
        sd.wait()

        peak = int(np.abs(audio).max())

        report(
            "microphone records at 16 kHz",
            True,
            f"{info['name']}, peak level {peak}"
        )

        report(
            "microphone level",
            peak >= 100,
            "Audio level is sufficient" if peak >= 100
            else "Almost silent. Check microphone permission and input volume."
        )

    except Exception as exc:
        report(
            "microphone records at 16 kHz",
            False,
            str(exc)
        )
        report(
            "microphone level",
            False,
            "Cannot verify microphone level"
        )


def check_model_files():
    for path in MODEL_FILES:
        report(f"model file {path.name}", path.is_file(),
               str(path) if path.is_file() else "missing - run setup.bat")


def check_vosk_model():
    found = VOSK_MODEL_DIR.is_dir()
    detail = str(VOSK_MODEL_DIR) if found else (
        f"Not found. Download vosk-model-small-en-us-0.15 and unzip it to {VOSK_MODEL_DIR}")
    report("vosk model folder", found, detail)


if __name__ == "__main__":
    print(f"Project folder: {PROJECT_ROOT}\n")
    check_python()
    check_imports()
    check_torch()
    check_model_files()
    check_camera_and_mediapipe()
    check_microphone()
    check_vosk_model()
    print()
    passed = sum(results)
    print(f"{passed}/{len(results)} checks passed.")
    sys.exit(0 if all(results) else 1)
