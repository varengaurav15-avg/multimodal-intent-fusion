"""The live system: perception -> evidence -> Stage 1 gates -> Stage 2 scoring -> action.

Threads
  perception  camera -> hands, face/head pose, gaze, learned + canned gestures, wave toggle,
              recording, gaze calibration, MJPEG frames (one loop, ~30 fps)
  face-id     ArcFace embeddings off the perception thread (they take ~30 ms on CPU)
  decisions   collects gesture + speech inputs into "episodes", scores them, executes
  speech      SpeechService (its own threads: mic, Whisper, Vosk, LLM)

Everything the UI shows comes from snapshot() (polled ~20x/s) and the event queue.
For tests and headless runs, construct with RuntimeOptions(camera=False, speech=False) and
drive it with inject_*() + tick(now).
"""
from __future__ import annotations

import logging
import math
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from canvas_app.common.config import TRACKING
from canvas_app.core.profiles import Profile, ProfileStore
from canvas_app.eventlog.logger import EventLog
from canvas_app.fusion.engine import EngineConfig, ScoringEngine
from canvas_app.fusion.evidence import (gaze_evidence, gesture_evidence, point_to_target_probs,
                                        speech_quality, voice_evidence)
from canvas_app.fusion.types import Candidate, Decision, ModalityEvidence, Target
from canvas_app.gating.gates import EngagementToggle, IntentGate, motion_features
from canvas_app.maintenance.scenario import (COMMANDS, GESTURE_TO_COMMAND, PARTS, TOOLS, WorkOrder,
                                             vocabulary)
from canvas_app.speech.understanding import SpeechInterpretation

log = logging.getLogger("runtime")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
GUEST = Profile("guest", "Guest", "guest")


# ====================================================================== small types
@dataclass
class RuntimeOptions:
    camera: bool = True
    speech: bool = True
    use_whisper: bool = True
    use_llm: bool = True
    whisper_model: str = "large-v3-turbo"
    gesture_model: Optional[str] = None      # None = models/gesture/active.json, else first found
    face_id: bool = True
    canned: bool = True
    overlay: bool = True
    log: bool = True
    start_engaged: bool = True               # G_toggle starts ON (a wave turns it off/on)
    pointer_sigma: float = 0.045             # hand-pointer uncertainty, screen fraction
    gesture_wait_s: float = 0.9              # how long a gesture waits for speech
    speech_wait_s: float = 0.25              # how long speech waits for a gesture
    max_wait_s: float = 4.0                  # while the user is still talking
    pending_timeout_s: float = 10.0
    assistant_name: str = "Nova"             # saying the name always reaches the assistant
    proactive: bool = True                   # the assistant may speak up on its own
    suggestion_timeout_s: float = 12.0


@dataclass
class GestureInput:
    label: str
    conf: float
    hand: str
    t: float
    source: str = "model"                    # model | canned | wave | ui
    times: List[float] = field(default_factory=list)
    wrist: List[np.ndarray] = field(default_factory=list)
    hand_scale: float = 0.1


@dataclass
class PointerSample:
    t: float
    pointer: Optional[Tuple[float, float]]   # dominant hand cursor (screen 0..1)
    pointing: bool                           # index extended, others curled
    gaze: Optional[Tuple[float, float]]
    yaw: Optional[float]
    pitch: Optional[float]
    face: bool
    wrist_in_region: bool


@dataclass
class Episode:
    opened: float
    deadline: float
    speech: Optional[SpeechInterpretation] = None
    gesture: Optional[GestureInput] = None
    speech_t: Optional[float] = None


@dataclass
class Pending:
    kind: str                                # confirm | clarify | ask_target
    decision: Decision
    options: List[Candidate]
    created: float
    expires: float
    command: Optional[str] = None            # for ask_target

    def as_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "command": self.command,
                "options": [{"command": c.command, "target": c.target,
                             "target_name": PARTS[c.target].name if c.target in PARTS else None}
                            for c in self.options],
                "expires_in": round(max(0.0, self.expires - time.perf_counter()), 1),
                "episode": self.decision.episode_id}


def is_pointing(lm: np.ndarray) -> bool:
    """Index finger extended, middle/ring/pinky curled (distances from the wrist)."""
    w = lm[0, :2]
    d = lambda i: float(np.linalg.norm(lm[i, :2] - w))  # noqa: E731
    index_out = d(8) > d(6) * 1.15
    others_in = sum(d(tip) < d(pip) * 1.05 for tip, pip in ((12, 10), (16, 14), (20, 18))) >= 2
    return index_out and others_in


def default_targets() -> List[Target]:
    """2-D layout used when no front end reports screen positions (tests, test mode)."""
    out: List[Target] = []
    for p in PARTS.values():
        a = math.radians(p.layout.get("angle", 0.0))
        z = p.layout.get("z", 1.0)
        if "angle" in p.layout:
            rad = {"fan": 0.30 if p.id.startswith("bolt") else 0.20, "sensors": 0.14}.get(p.group, 0.10)
            cy = 0.2 if p.group == "harness" else 0.5   # harness ring drawn above the engine
            x, y = 0.25 + 0.55 * z / 2.7 + rad * 0.6 * math.cos(a), cy + rad * math.sin(a)
        else:                                    # core parts on their own row under the engine
            x, y = 0.08 + 0.84 * z / 2.7, 0.9
        out.append(Target(p.id, p.name, round(x, 4), round(y, 4), 0.02, p.aliases, p.group, True))
    return out


TOOL_NAMES = {t.id: t.name for t in TOOLS}


# ====================================================================== runtime
class Runtime:
    def __init__(self, opts: Optional[RuntimeOptions] = None) -> None:
        self.opts = opts or RuntimeOptions()
        self.preflight: Dict[str, Dict[str, str]] = {}
        self.events: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=2000)
        self._inputs: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._threads: List[threading.Thread] = []

        from canvas_app.fusion.learned_weights import LearnedWeights
        self.learned_weights = LearnedWeights.load()
        self.engine = ScoringEngine(COMMANDS, EngineConfig(), weight_fn=self.learned_weights)
        self.toggle = EngagementToggle(start_on=self.opts.start_engaged)
        self.intent = IntentGate()
        self.work = WorkOrder()
        self.store = ProfileStore()
        self.db = self.store.db                    # data/app.db (core/db.py); None = files only
        self.eventlog: Optional[EventLog] = EventLog(db=self.db) if self.opts.log else None

        self.mode = "demo"                         # demo | test
        self.decision_hooks: List[Callable[[Decision, Dict[str, Any]], None]] = []
        self.target_override: Optional[List[Target]] = None
        self._ui_targets: Optional[List[Target]] = None
        self._ui_targets_t = 0.0

        self.history: Deque[PointerSample] = deque(maxlen=300)   # ~10 s at 30 fps
        self.episode: Optional[Episode] = None
        self.pending: Optional[Pending] = None
        self.last_decision: Optional[Dict[str, Any]] = None
        self.last_transcript: Optional[Dict[str, Any]] = None

        # perception state (written by the perception thread)
        self.fps = 0.0
        self.hands_view: List[Dict[str, Any]] = []
        self.face_view: Dict[str, Any] = {"present": False}
        self.gaze_point: Optional[Tuple[float, float]] = None
        self.gesture_probs: Dict[str, Dict[str, float]] = {}
        self.canned_view: Dict[str, Any] = {}
        self._jpeg: Optional[bytes] = None
        self._jpeg_id = 0
        self._overlay_hands: List[Tuple[np.ndarray, str]] = []   # latest skeletons for the video
        self.jpeg_cond = threading.Condition()

        # user / security
        self.user: Profile = GUEST
        self.user_present = False
        self.user_live = False
        self.match_score = 0.0
        self._face_last_seen = -math.inf
        self._cand_user: Optional[str] = None
        self._cand_count = 0
        self.liveness = None
        self.enroll = None
        self.enroll_meta: Dict[str, str] = {}
        self._face_job: Optional[Tuple[np.ndarray, np.ndarray, float, Optional[float], Optional[float]]] = None
        self._face_job_cond = threading.Condition()
        from canvas_app.security.onboarding import StrangerWatch
        self.stranger = StrangerWatch()           # new face -> offer the one-minute setup
        from canvas_app.security.face_id import FaceAdapter
        self.face_adapter = FaceAdapter()         # Face ID follows slow changes in appearance

        # gaze
        self.gaze_model = None
        self._gaze_filter = None
        self.calib: Optional[Dict[str, Any]] = None

        # components created in start()
        self.camera = self.hands = self.face = self.recognizer = self.canned = None
        self.hold = self.wave = self.faceid = self.speech = None
        from canvas_app.recording.recorder import ClipRecorder
        self.recorder = ClipRecorder()

        # assistant: open conversation + speaking up on its own (canvas_app/assistant/)
        from canvas_app.assistant.chat import Assistant
        from canvas_app.assistant.proactive import ProactiveMonitor
        self.assistant = Assistant(self._llm, self._facts, self.emit, self._answer, name=self.opts.assistant_name)
        self.proactive = ProactiveMonitor()
        self._proactive_next = 0.0
        self._proactive_id = 0
        self._focus_state: Tuple[Optional[str], float] = (None, 0.0)
        self._tts_on = False
        self._wake_until = -math.inf              # "Hey Nova" heard: listening for the request

    # ------------------------------------------------------------------ events / logging
    def emit(self, type_: str, **payload: Any) -> None:
        ev = {"type": type_, "t": time.time(), **payload}
        try:
            self.events.put_nowait(ev)
        except queue.Full:
            try:
                self.events.get_nowait()
                self.events.put_nowait(ev)
            except queue.Empty:
                pass
        if self.eventlog is not None and type_ not in ("calibration_dot", "partial"):
            try:
                self.eventlog.log(type_, **payload)
            except Exception:  # noqa: BLE001 - logging must never break the demo
                pass

    def _pf(self, key: str, status: str, detail: str = "") -> None:
        self.preflight[key] = {"status": status, "detail": detail}
        self.emit("preflight", key=key, status=status, detail=detail)

    # ------------------------------------------------------------------ startup
    def start(self) -> None:
        """Load everything (slow parts in background threads) and start the loops."""
        self._spawn(self._decision_loop, "decisions")
        self._pf("engine", "ok", f"{len(COMMANDS)} commands, {len(PARTS)} parts")
        self._pf("intent_gate", "ok", self.intent.mode)
        self._pf("weights", "ok", "learned (trial data)" if self.learned_weights else "rule: base x input quality")
        if self.opts.camera:
            self._spawn(self._power_watch, "power")
            self._spawn(self._load_vision_and_run, "perception")
        else:
            self._pf("camera", "off", "camera disabled")
        if self.opts.speech:
            self._spawn(self._load_speech, "speech-load")
        else:
            self._pf("speech", "off", "speech disabled")

    def _power_watch(self, interval_s: float = 15.0) -> None:
        from canvas_app.common.power import power_preflight
        last = None
        while True:
            now = power_preflight()
            if now != last:
                self._pf("power", *now)
                last = now
            if self._stop.wait(interval_s):
                return

    def _spawn(self, fn: Callable[[], None], name: str) -> None:
        th = threading.Thread(target=self._guard(fn, name), name=name, daemon=True)
        th.start()
        self._threads.append(th)

    def _guard(self, fn: Callable[[], None], name: str) -> Callable[[], None]:
        def run() -> None:
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                log.exception("thread %s crashed", name)
                self._pf(name, "error", repr(exc))
        return run

    def stop(self) -> None:
        self._stop.set()
        with self._face_job_cond:
            self._face_job_cond.notify_all()
        for comp in (self.speech, self.canned, self.hands, self.face, self.camera):
            try:
                if comp is None:
                    continue
                (getattr(comp, "close", None) or getattr(comp, "release"))()
            except Exception:  # noqa: BLE001
                pass
        if self.eventlog:
            self.eventlog.close()

    def _load_speech(self) -> None:
        from canvas_app.speech.service import SpeechService
        self._pf("speech", "loading", "Whisper, Vosk and the local LLM")
        svc = SpeechService(COMMANDS, vocabulary() + [self.opts.assistant_name.lower()], self.targets,
                            self.work.context_text,
                            lambda: self.pending is not None, use_whisper=self.opts.use_whisper,
                            use_llm=self.opts.use_llm, whisper_model=self.opts.whisper_model,
                            wake_name=self.opts.assistant_name)
        svc.load(lambda k, v: self._pf(k, "ok" if v.startswith("ok") else "warn", v))
        svc.start()
        self.speech = svc
        self._pf("microphone", "ok" if svc.status.get("microphone", "").startswith("ok") else "error",
                 svc.status.get("microphone", ""))
        self._pf("speech", "ok", "listening")
        self._spawn(self._speech_pump, "speech-pump")
        if svc.live is not None:
            self._spawn(self._live_pump, "speech-live-pump")

    def _speech_pump(self) -> None:
        while not self._stop.is_set():
            try:
                interp = self.speech.results.get(timeout=0.2)
            except queue.Empty:
                continue
            self._inputs.put(("speech", interp))
            try:
                while True:
                    tr = self.speech.transcripts.get_nowait()
                    self.emit("asr", **tr)
            except queue.Empty:
                pass

    def _live_pump(self) -> None:
        """Live words while the user speaks (UI captions) and the wake word, without waiting
        for the end of the utterance."""
        while not self._stop.is_set():
            try:
                ev = self.speech.live_events.get(timeout=0.2)
            except queue.Empty:
                continue
            if ev["kind"] == "partial":
                self.emit("partial", text=ev["text"])
            elif ev["kind"] == "wake":
                self._inputs.put(("wake", {"text": ev["text"], "source": "voice"}))

    def _load_vision_and_run(self) -> None:
        from canvas_app.common.camera import Camera
        from canvas_app.perception.canned import CannedGestures, HoldDetector, WaveDetector
        from canvas_app.perception.face import FaceTracker
        from canvas_app.perception.hands import HandTracker

        self._pf("camera", "loading")
        self.camera = Camera(TRACKING.camera_index, TRACKING.camera_width, TRACKING.camera_height,
                             TRACKING.camera_fps, threaded=TRACKING.threaded_camera)
        self._pf("camera", "ok", "{}x{}".format(*self.camera.size))
        self.hands = HandTracker()
        self._pf("hands", "ok", "MediaPipe Hand Landmarker, 2 hands")
        self.face = FaceTracker()
        self._pf("face", "ok", "MediaPipe Face Landmarker + blendshapes")
        self._load_gesture_model()
        if self.opts.canned:
            self.canned = CannedGestures()
            self._pf("canned_gestures", "ok" if self.canned.available else "warn",
                     "MediaPipe GestureRecognizer" if self.canned.available else self.canned.error)
        self.hold, self.wave = HoldDetector(), WaveDetector()
        if self.opts.face_id:
            self._spawn(self._face_loop, "face-id")
        if getattr(self.camera, "threaded", False):
            self._spawn(self._preview_loop, "video-preview")
        self._perception_loop()

    def _load_gesture_model(self, name: Optional[str] = None) -> None:
        import json
        from canvas_app.learning.recognizer import GestureRecognizer
        gdir = PROJECT_ROOT / "models" / "gesture"
        name = name or self.opts.gesture_model
        if name is None and (gdir / "active.json").is_file():
            name = json.loads((gdir / "active.json").read_text(encoding="utf-8")).get("name")
        if name is None:
            found = sorted(p.stem for p in gdir.glob("*.onnx")) if gdir.is_dir() else []
            name = next((n for n in ("ensemble", "cnn", "gru", "transformer", "stgcn") if n in found),
                        found[0] if found else None)
        if name is None:
            self.recognizer = None
            self._pf("gesture_model", "warn", "not trained yet: using MediaPipe's gestures + wave detector")
            return
        try:
            self.recognizer = GestureRecognizer(name)
            self._pf("gesture_model", "ok", f"{name} (tau={self.recognizer.tau:.2f})")
            if self.user.id != "guest":                # signed in before the model finished loading
                self._load_user_gestures(self.user.id)
        except Exception as exc:  # noqa: BLE001
            self.recognizer = None
            self._pf("gesture_model", "warn", f"{name}: {exc}")

    # ------------------------------------------------------------------ targets
    def set_ui_targets(self, items: Sequence[Dict[str, Any]]) -> None:
        """Front end reports where each part is on screen (projected from 3-D), ~15x/s."""
        out: List[Target] = []
        for it in items:
            pid = str(it.get("id"))
            p = PARTS.get(pid)
            if p is None:
                continue
            out.append(Target(pid, p.name, float(it["x"]), float(it["y"]), float(it.get("r", 0.02)),
                              p.aliases, p.group, bool(it.get("visible", True))))
        with self._lock:
            self._ui_targets, self._ui_targets_t = out, time.perf_counter()

    def targets(self) -> List[Target]:
        with self._lock:
            if self.target_override is not None:
                return list(self.target_override)
            if self._ui_targets and time.perf_counter() - self._ui_targets_t < 3.0:
                return list(self._ui_targets)
        return default_targets()

    # ------------------------------------------------------------------ perception
    def _perception_loop(self) -> None:
        from canvas_app.perception.gaze import pursuit_dot  # noqa: F401  (used by calibration)
        import concurrent.futures as cf
        frames, t_fps = 0, time.perf_counter()
        x0, y0, x1, y1 = TRACKING.cursor_region
        # face and MediaPipe's canned gestures run alongside the hand tracker (each model is only
        # ever used from one thread at a time); the live video is sent by _preview_loop at the
        # camera's own frame rate, so a slow frame here never makes the picture stutter
        pool = cf.ThreadPoolExecutor(max_workers=2, thread_name_prefix="perception")
        separate_preview = getattr(self.camera, "threaded", False)
        canned_on = self.canned is not None and self.canned.available
        while not self._stop.is_set():
            pkt = self.camera.read()
            if pkt is None:
                continue
            frame, t, _ = pkt
            f_face = pool.submit(self.face.process, frame, t)
            f_canned = pool.submit(self.canned.process, frame, t) if canned_on else None
            hands = self.hands.process(frame, t)
            self._overlay_hands = [(h.landmarks[:, :2].copy(), h.handedness.lower()) for h in hands]
            yaw, pitch = f_face.result()
            raw_yaw, raw_pitch = self.face.raw_yaw, self.face.raw_pitch
            face_ok = self.face.detected
            gaze = self._update_gaze(raw_yaw, raw_pitch, t)

            prim = hands[0] if hands else None
            pointer = tuple(prim.cursor) if prim is not None else None
            sample = PointerSample(t, pointer, bool(prim is not None and is_pointing(prim.landmarks)), gaze,
                                   yaw, pitch, face_ok,
                                   bool(prim is not None and x0 <= prim.landmarks[0, 0] <= x1
                                        and y0 <= prim.landmarks[0, 1] <= y1 + 0.25))
            self.history.append(sample)

            # gestures: learned model, MediaPipe canned (static + thumbs), wave
            if self.recognizer is not None and not self.recorder.recording:
                for ev in self.recognizer.update(hands, t):
                    self._inputs.put(("gesture", GestureInput(ev.label, ev.confidence, ev.hand, ev.t_fired,
                                                              "model", ev.times, ev.wrist, ev.hand_scale)))
                self.gesture_probs = {s: {c: round(float(v), 3) for c, v in zip(self.recognizer.classes, p)}
                                      for s, p in self.recognizer.last_probs.items() if p is not None}
            if f_canned is not None:
                res = f_canned.result()
                self.canned_view = {s: {"label": r.label, "score": round(r.score, 2)} for s, r in res.items()}
                if not self.recorder.recording:
                    for ev in self.hold.update(res, t):
                        self._on_canned(ev, t)
            if not self.recorder.recording:
                wv = self.wave.update(hands, t)
                if wv is not None:
                    self._inputs.put(("gesture", GestureInput("wave", wv[2], wv[0], t, "wave",
                                                              wrist=[np.array([0.0, wv[1]])])))

            # sessions
            take = self.recorder.feed(hands, t)
            if take is not None:
                self.emit("take", ok=take.ok, message=take.message, label=take.label, hand=take.hand,
                          saved=len(take.saved), missing=round(take.missing_fraction, 3), preview=take.preview,
                          feedback=self._take_feedback(take))
            self._calibration_step(t, raw_yaw, raw_pitch, gaze)
            if self.opts.face_id and face_ok and self.face.landmarks is not None:
                with self._face_job_cond:
                    self._face_job = (frame, self.face.landmarks.copy(), t, raw_yaw, raw_pitch)
                    self._face_job_cond.notify()
            if face_ok:
                self._face_last_seen = t
            if self.liveness is not None:
                self._liveness_step(t, yaw)

            # views for the UI
            self.hands_view = [{"hand": h.handedness.lower(), "cursor": [round(h.cursor[0], 4), round(h.cursor[1], 4)],
                                "score": round(h.score, 3), "pointing": bool(is_pointing(h.landmarks)),
                                "landmarks": np.round(h.landmarks[:, :2], 4).tolist()} for h in hands]
            self.face_view = {"present": face_ok, "yaw": None if yaw is None else round(yaw, 1),
                              "pitch": None if pitch is None else round(pitch, 1),
                              "blink": round(max(self.face.blendshapes.get("eyeBlinkLeft", 0),
                                                 self.face.blendshapes.get("eyeBlinkRight", 0)), 2)
                              if face_ok else None}
            frames += 1
            if not separate_preview:
                self._publish_jpeg(frame, self._overlay_hands)
            if t - t_fps >= 1.0:
                self.fps, frames, t_fps = frames / (t - t_fps), 0, t
        pool.shutdown(wait=False)

    def _preview_loop(self) -> None:
        """Live video for the UI at the camera's full frame rate, with the latest hand skeleton."""
        last = -1
        while not self._stop.is_set():
            pkt = self.camera.latest(last, timeout=0.5)
            if pkt is None:
                continue
            frame, _, last = pkt
            self._publish_jpeg(frame, self._overlay_hands)

    def _publish_jpeg(self, frame: np.ndarray, hands) -> None:
        """hands: [(landmarks (21, 2) as 0..1 fractions, "left" | "right"), ...]"""
        import cv2
        img = frame
        if self.opts.overlay and hands:
            from canvas_app.perception.hands import HAND_CONNECTIONS
            img = frame.copy()
            h, w = img.shape[:2]
            for lm, side in hands:
                pts = (lm * [w, h]).astype(int)
                col = (255, 200, 90) if side == "right" else (120, 220, 255)
                for a, b in HAND_CONNECTIONS:
                    cv2.line(img, tuple(pts[a]), tuple(pts[b]), col, 2, cv2.LINE_AA)
                for p in pts:
                    cv2.circle(img, tuple(p), 3, (255, 255, 255), -1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 72])
        if ok:
            with self.jpeg_cond:
                self._jpeg, self._jpeg_id = buf.tobytes(), self._jpeg_id + 1
                self.jpeg_cond.notify_all()

    def latest_jpeg(self, after_id: int, timeout: float = 1.0) -> Tuple[Optional[bytes], int]:
        with self.jpeg_cond:
            self.jpeg_cond.wait_for(lambda: self._jpeg_id > after_id or self._stop.is_set(), timeout)
            return self._jpeg, self._jpeg_id

    def _on_canned(self, ev, t: float) -> None:
        if ev.label in ("thumbs_up", "thumbs_down"):
            self._inputs.put(("gesture", GestureInput(ev.label, ev.score, ev.hand, t, "canned")))
        elif self.recognizer is None and ev.label in ("fist", "peace"):
            # learned model not trained yet: static gestures from MediaPipe's recogniser
            self._inputs.put(("gesture", GestureInput(ev.label, ev.score, ev.hand, t, "canned")))

    # ------------------------------------------------------------------ gaze
    def set_gaze_model(self, model) -> None:
        from canvas_app.perception.gaze import GazeMapper
        self.gaze_model = model
        self._gaze_filter = GazeMapper(model) if model is not None else None

    def _update_gaze(self, raw_yaw, raw_pitch, t) -> Optional[Tuple[float, float]]:
        if self._gaze_filter is None:
            self.gaze_point = None
            return None
        self.gaze_point = self._gaze_filter.update(raw_yaw, raw_pitch, t)
        return self.gaze_point

    def start_calibration(self) -> Dict[str, Any]:
        from canvas_app.perception.gaze import PURSUIT_SECONDS, PursuitCollector
        if not self.opts.camera:
            raise RuntimeError("camera is off")
        t0 = time.perf_counter() + 1.0               # 1 s "get ready"
        checks = [(0.5, 0.5), (0.15, 0.2), (0.85, 0.2), (0.85, 0.8), (0.15, 0.8)]
        self.calib = {"collector": PursuitCollector(self.user.id), "t0": t0, "phase": "pursuit",
                      "duration": PURSUIT_SECONDS, "checks": checks, "check_dur": 1.6, "model": None,
                      "check_buf": []}
        info = {"starts_in": 1.0, "duration": PURSUIT_SECONDS, "checks": checks, "check_duration": 1.6}
        self.emit("calibration", phase="pursuit", **info)
        return info

    def _calibration_step(self, t: float, raw_yaw, raw_pitch, gaze) -> None:
        from canvas_app.perception.gaze import pursuit_dot
        c = self.calib
        if c is None or t < c["t0"]:
            return
        el = t - c["t0"]
        if c["phase"] == "pursuit":
            if el <= c["duration"]:
                c["collector"].add(t, pursuit_dot(el, c["duration"]), raw_yaw, raw_pitch)
                return
            try:
                model = c["collector"].fit()
            except ValueError as exc:
                self.calib = None
                self.emit("calibration", phase="failed", message=str(exc))
                return
            c["model"], c["phase"], c["t_check"] = model, "check", t
            self.emit("calibration", phase="check", sigma=[round(model.sigma_x, 4), round(model.sigma_y, 4)])
            return
        if c["phase"] == "check":
            k = int((t - c["t_check"]) // c["check_dur"])
            if k != c.get("check_k", 0):                         # moved on: score the previous dot
                prev_k = c.get("check_k", 0)
                if c["check_buf"]:
                    c["collector"].add_check(c["checks"][prev_k], tuple(np.mean(c["check_buf"], axis=0)))
                c["check_k"], c["check_buf"] = k, []
            if k >= len(c["checks"]):
                model = c["model"]
                model.check_error = c["collector"].check_error
                path = self.store.path(self.user.id, "gaze.json") if self.user.id != "guest" \
                    else PROJECT_ROOT / "data" / "profiles" / "_guest_gaze.json"
                model.save(path)
                self.set_gaze_model(model)
                self.calib = None
                err = model.check_error
                self.emit("calibration", phase="done", check_error=None if err is None else round(err, 4),
                          sigma=[round(model.sigma_x, 4), round(model.sigma_y, 4)], lag_s=round(model.lag_s, 3),
                          quality="good" if err is not None and err < 0.08 else "ok" if err is not None and err < 0.14 else "poor")
                return
            in_dot = (t - c["t_check"]) - k * c["check_dur"]
            if raw_yaw is not None and in_dot > 0.7:               # let the head settle first
                c["check_buf"].append(c["model"].to_screen(raw_yaw, raw_pitch))

    def load_user_gaze(self, user_id: str) -> None:
        from canvas_app.perception.gaze import load_calibration
        path = self.store.path(user_id, "gaze.json")
        try:
            self.set_gaze_model(load_calibration(path) if path.is_file() else None)
        except Exception:  # noqa: BLE001
            self.set_gaze_model(None)

    # ------------------------------------------------------------------ face ID
    def _face_loop(self) -> None:
        from canvas_app.security.face_id import FaceID
        try:
            self.faceid = FaceID()
            self._pf("face_id", "ok", f"ArcFace, {len(self.store.faces)} enrolled")
        except Exception as exc:  # noqa: BLE001
            self._pf("face_id", "warn", f"unavailable: {exc}")
            return
        while not self._stop.is_set():
            with self._face_job_cond:
                self._face_job_cond.wait_for(lambda: self._face_job is not None or self._stop.is_set(), 1.0)
                job, self._face_job = self._face_job, None
            if job is None:
                continue
            frame, lm, t, raw_yaw, raw_pitch = job
            enrolling = self.enroll is not None
            emb = self.faceid.observe(frame, lm, t, force=enrolling)
            q, reason = self.faceid.last_quality
            if enrolling:
                self._enroll_step(emb, raw_yaw, raw_pitch, q, reason, t)
            elif emb is not None:
                self._identify_step(emb, t)
            time.sleep(0.12 if enrolling else 0.2)

    def _identify_step(self, emb: np.ndarray, t: float) -> None:
        from canvas_app.security.face_id import identify
        res = identify(emb, self.store.faces)
        self.match_score = res.score
        uid = res.user or "guest"
        if uid == self._cand_user:
            self._cand_count += 1
        else:
            self._cand_user, self._cand_count = uid, 1
        need = 2 if uid != "guest" else 6          # switching to guest needs longer evidence
        if self._cand_count >= need and uid != self.user.id:
            self._set_user(self.store.profiles.get(uid, GUEST), res.score)
        if res.user is not None and res.user == self.user.id and self.faceid is not None:
            self._maybe_adapt_face(res.user, emb, res.score, t)
        busy = (self.enroll is not None or self.calib is not None or self.recorder.recording
                or self.liveness is not None)
        offer = self.stranger.observe(emb, res.user is not None, t, busy=busy)
        if offer is not None:
            self.emit("new_face", **offer)

    def _maybe_adapt_face(self, uid: str, emb: np.ndarray, score: float, t: float) -> None:
        """Slow Face ID adaptation (beard, haircut): see security/face_id.py FaceAdapter."""
        from canvas_app.security.face_id import ADAPT_MAX_SAMPLES
        anchors = self.store.anchors.get(uid)
        if anchors is None:
            return
        adaptive = self.store.adaptive.get(uid, np.zeros((0, anchors.shape[1]), np.float32))
        try:
            if self.face_adapter.consider(uid, emb, anchors, adaptive, self.store.faces,
                                          self.faceid.last_quality[0], self.user_live, t):
                self.store.add_face_sample(uid, emb, score, ADAPT_MAX_SAMPLES)
                self.emit("face_adapted", user=uid, score=round(score, 3),
                          samples=int(len(self.store.adaptive.get(uid, ()))))
        except Exception:  # noqa: BLE001 - adaptation is optional; recognition carries on
            log.exception("face adaptation failed")

    def _set_user(self, profile: Profile, score: float = 0.0) -> None:
        prev = self.user.id
        self.user, self.user_live = profile, False
        self.liveness = None
        self.assistant.reset()                       # a new person: a new conversation
        if profile.id != "guest":
            self.store.touch(profile.id)
            self.load_user_gaze(profile.id)
            self._load_user_gestures(profile.id)
            self.start_liveness()
        else:
            gp = PROJECT_ROOT / "data" / "profiles" / "_guest_gaze.json"
            if gp.is_file():
                from canvas_app.perception.gaze import load_calibration
                self.set_gaze_model(load_calibration(gp))
            else:
                self.set_gaze_model(None)
            if self.recognizer is not None:
                self.recognizer.set_prototypes(None)
        self.emit("user", previous=prev, **self.user_view(), score=round(score, 3))

    def _take_feedback(self, take) -> Dict[str, Any]:
        """What the live recogniser makes of a just-recorded take (instant feedback in the setup)."""
        from canvas_app.security.onboarding import take_feedback
        if not take.ok or take.label == "none" or not take.saved:
            return {}
        rec = self.recognizer
        if rec is None:
            return take_feedback(take.label, None, model_ready=False)
        try:
            from canvas_app.learning.dataset import RawClip
            from canvas_app.learning.live_eval import replay
            z = np.load(take.saved[0], allow_pickle=False)
            raw = RawClip(np.asarray(z["landmarks"], np.float64)[..., :2], np.asarray(z["timestamps"], np.float64),
                          str(z["handedness"]), take.label, float(z["aspect"]))
            got = replay(rec, raw)
            rec.reset()                            # live tracking starts clean after the take
            return take_feedback(take.label, got, model_ready=True)
        except Exception:  # noqa: BLE001 - feedback is a nicety, never an error
            log.exception("take feedback failed")
            return take_feedback(take.label, None, model_ready=False)

    def _protos_stale(self, user_id: str, path: Path) -> bool:
        """Prototypes are embeddings of ONE model: rebuild after retraining or after new takes."""
        from canvas_app.recording.recorder import CLIP_DIR
        clips = list((CLIP_DIR / user_id).rglob("*.npz"))
        if not clips:
            return False
        if not path.is_file():
            return True
        built = path.stat().st_mtime
        model = getattr(self.recognizer, "model_path", None)
        newest_clip = max(p.stat().st_mtime for p in clips)
        return newest_clip > built or (model is not None and model.is_file() and model.stat().st_mtime > built)

    def _load_user_gestures(self, user_id: str) -> None:
        if self.recognizer is None:
            return
        path = self.store.path(user_id, "gesture_protos.npz")
        try:
            if self._protos_stale(user_id, path):
                from canvas_app.learning.enrollment import enroll_from_clips
                info = enroll_from_clips(self.recognizer, user_id, path)
                self.emit("gestures_personalised", user=user_id, classes=info["classes"])
        except Exception:  # noqa: BLE001 - too few takes yet, or unreadable clips: model alone still works
            log.info("personal gesture prototypes not rebuilt for %s", user_id, exc_info=True)
        if path.is_file():
            from canvas_app.learning.enrollment import Prototypes
            try:
                self.recognizer.set_prototypes(Prototypes.load(path))
                return
            except Exception:  # noqa: BLE001
                pass
        self.recognizer.set_prototypes(None)

    def start_liveness(self) -> None:
        from canvas_app.security.face_id import LivenessChallenge
        self.liveness = LivenessChallenge.random(time.perf_counter())
        self.emit("liveness", state="started", prompt=self.liveness.prompt, steps=self.liveness.steps)

    def _liveness_step(self, t: float, yaw: Optional[float]) -> None:
        lv = self.liveness
        before = lv.index
        same = self.face.detected and self.user.id != "guest"
        lv.update(t, self.face.blendshapes, yaw, same)
        if lv.passed:
            self.user_live, self.liveness = True, None
            self.emit("liveness", state="passed", prompt="Verified")
        elif lv.failed:
            self.liveness = None
            self.emit("liveness", state="failed", prompt="Verification failed. Look at the camera to retry.")
        elif lv.index != before:
            self.emit("liveness", state="step", prompt=lv.prompt, index=lv.index)

    @property
    def operator_verified(self) -> bool:
        if self.user.id == "guest" or not self.user.can_sign_off or not self.user_live:
            return False
        return not self.opts.camera or time.perf_counter() - self._face_last_seen < 2.0

    def start_enrollment(self, name: str, role: str = "technician") -> Dict[str, Any]:
        from canvas_app.security.face_id import EnrollmentSession
        if not name.strip():
            raise ValueError("name required")
        self.enroll = EnrollmentSession()
        self.enroll_meta = {"name": name.strip(), "role": role}
        self.emit("enroll", state="started", hint=self.enroll.hint, progress=self.enroll.progress)
        return {"poses": list(self.enroll.progress)}

    def cancel_enrollment(self) -> None:
        self.enroll = None
        self.emit("enroll", state="cancelled")

    def _enroll_step(self, emb, raw_yaw, raw_pitch, q, reason, t) -> None:
        s = self.enroll
        if s is None:
            return
        if emb is not None and raw_yaw is not None:
            got = s.add(emb, raw_yaw, raw_pitch, q, reason, t)
            if got:
                self.emit("enroll", state="progress", pose=got, progress=s.progress, hint=s.hint)
        else:
            s.hint = reason if q < 0.5 else s.hint
        if s.done:
            from canvas_app.security.face_id import identify
            embs = s.embeddings()
            consistency = s.self_consistency()
            # refuse to enroll a face that already belongs to someone else
            dup = identify(embs.mean(0) / np.linalg.norm(embs.mean(0)), self.store.faces)
            if dup.user is not None:
                self.enroll = None
                self.emit("enroll", state="failed",
                          message=f"This face is already enrolled as {self.store.profiles[dup.user].name}.")
                return
            p = self.store.create(self.enroll_meta["name"], self.enroll_meta["role"])
            self.store.set_face(p.id, embs)
            self.enroll = None
            self.emit("enroll", state="done", user=p.id, name=p.name, consistency=round(consistency, 3))
            self._cand_user, self._cand_count = p.id, 0
            self._set_user(p, 1.0)

    def user_view(self) -> Dict[str, Any]:
        return {"id": self.user.id, "name": self.user.name, "role": self.user.role,
                "verified": self.operator_verified, "live": self.user_live,
                "can_sign_off": self.user.can_sign_off,
                "present": (time.perf_counter() - self._face_last_seen) < 2.0 if self.opts.camera else True,
                "has_gaze": self.gaze_model is not None}

    # ------------------------------------------------------------------ inputs (thread-safe)
    def inject_speech(self, interp: SpeechInterpretation) -> None:
        self._inputs.put(("speech", interp))

    def inject_gesture(self, g: GestureInput) -> None:
        self._inputs.put(("gesture", g))

    def inject_sample(self, s: PointerSample) -> None:
        self.history.append(s)

    def ui_resolve(self, action: str, index: Optional[int] = None) -> None:
        self._inputs.put(("ui", {"action": action, "index": index}))

    def ui_command(self, command: str, target: Optional[str] = None) -> None:
        """Touch / mouse fallback from the UI: executes directly (still checks operator rules)."""
        self._inputs.put(("ui", {"action": "command", "command": command, "target": target}))

    def ui_wake(self) -> None:
        """Tap on the assistant's orb: listen for a request, as if its name had been said."""
        self._inputs.put(("wake", {"source": "tap"}))

    def set_speaking(self, on: bool) -> None:
        """The UI's text-to-speech is playing: the mic must not treat it as a command."""
        self._tts_on = bool(on)
        if self.speech is not None:
            self.speech.set_speaking(on)

    def set_proactive(self, on: bool, announce: bool = True) -> None:
        """'Be quiet' / 'you can talk again' (voice, or the UI switch). Safety alerts always stay on."""
        self.proactive.muted = not on
        if announce:
            self._say("Okay, I'll speak up again when something needs you." if on else
                      "Okay, I'll stay quiet unless something is unsafe.", topic="mute")

    def _say(self, text: str, topic: str = "info", priority: int = 0,
             suggestion: Optional[Candidate] = None) -> None:
        """Something the assistant says on its own (the UI shows and speaks it)."""
        self._proactive_id += 1
        self.emit("assistant", id=f"p{self._proactive_id}", kind="proactive", state="done", text=text,
                  sentence=text, topic=topic, priority=priority,
                  suggestion=None if suggestion is None else {
                      "command": suggestion.command, "target": suggestion.target,
                      "target_name": PARTS[suggestion.target].name if suggestion.target in PARTS else None})

    # ------------------------------------------------------------------ assistant helpers
    def _llm(self):
        und = getattr(self.speech, "understanding", None) if self.speech is not None else None
        return getattr(und, "llm", None)

    def _facts(self) -> str:
        from canvas_app.assistant.chat import facts_text
        st = self.work.state()
        text = facts_text(self.work.context_text(), st["sensors"], {p: PARTS[p].name for p in PARTS},
                          st["history"], (self.user.name, getattr(self.user, "role", "guest")),
                          self._focus_state[0])
        # part cards of the parts that matter now (faults, selected, under the finger/gaze)
        ids = [f["part"] for f in st["faults"]] + [p for p in (st["selected"], self._focus_state[0]) if p]
        cards = [f"{PARTS[p].name}: part number {PARTS[p].part_number}, status {st['status'][p]}"
                 for p in dict.fromkeys(ids) if p in PARTS]
        changed = [f"{PARTS[p].name} {s}" for p, s in st["status"].items() if s != "ok" and p not in ids]
        return (text + "\nPart cards: " + "; ".join(cards) + "."
                + (f"\nOther parts not OK: {', '.join(changed)}." if changed else "")
                + "\nEvery other part is OK. Procedure steps per fault, in order: "
                + " | ".join(f"{PARTS[f['part']].name}: " + "; ".join(
                    s["text"] + (f" ({s['spec']})" if s.get("spec") else "")
                    + (f" [warning: {s['warning']}]" if s.get("warning") else "")
                    + (f" [tools: {', '.join(TOOL_NAMES.get(t, t) for t in s['tools'])}]" if s.get("tools") else "")
                    for s in f["steps"])
                    for f in st["faults"]))

    def _addressed(self, text: str, now: float) -> bool:
        """Small talk only reaches the assistant when meant for it: its name was said, or the user
        faces the screen with the system on (people chatting with each other are left alone)."""
        from canvas_app.assistant.chat import is_addressed
        if is_addressed(text, self.opts.assistant_name):
            return True
        if not self.toggle.on or len(text.split()) < 2:
            return False
        if not self.opts.camera:
            return True                              # typed / no camera: nothing to judge by
        smp = self._sample_at(now)
        return bool(smp and smp.face and smp.yaw is not None and abs(smp.yaw) <= 25.0)

    def _focus_part(self, now: float) -> Tuple[Optional[str], float]:
        """The part under the pointing finger (else the gaze) right now, and for how long."""
        pid = None
        smp = self.history[-1] if self.history else None
        if smp is not None and now - smp.t < 0.5:
            pt = (smp.pointer if smp.pointing else None) or smp.gaze
            if pt is not None:
                best = min(self.targets(), key=lambda t: (t.x - pt[0]) ** 2 + (t.y - pt[1]) ** 2, default=None)
                if best is not None and math.hypot(best.x - pt[0], best.y - pt[1]) <= max(1.5 * best.r, 0.04):
                    pid = best.id
        if pid != self._focus_state[0]:
            self._focus_state = (pid, now)
        return pid, (now - self._focus_state[1]) if pid else 0.0

    def _proactive_step(self, now: float) -> None:
        if not self.opts.proactive or self.mode != "demo":
            return
        from canvas_app.assistant.proactive import ProactiveContext
        focus, dwell = self._focus_part(now)
        busy = (self.enroll is not None or self.calib is not None or self.recorder.recording
                or self.liveness is not None or self.pending is not None or self.episode is not None
                or self.assistant.answering or self._tts_on or bool(self.speech and self.speech.listening))
        ctx = ProactiveContext(self.work.state(), {p: PARTS[p].name for p in PARTS}, self.user.id, self.user.name,
                               bool(self.face_view.get("present")), self.toggle.on, busy, focus, dwell)
        n = self.proactive.check(now, ctx)
        if n is None:
            return
        cand = Candidate(*n.suggestion) if n.suggestion else None
        self._say(n.text, n.kind, n.priority, cand)
        if cand is not None:                         # "yes" / thumbs up runs it (normal rules apply)
            dec = Decision("confirm", "suggestion", None, None, [], {}, {}, 0, 0, 0, 0, now)
            self.pending = Pending("suggest", dec, [cand], now, now + self.opts.suggestion_timeout_s)
            self.emit("pending", state="open", **self.pending.as_dict())

    def set_toggle(self, on: bool) -> None:
        self.toggle.set(on, source="ui")
        self.emit("toggle", on=self.toggle.on, source="ui")

    # ------------------------------------------------------------------ decision loop
    def _decision_loop(self) -> None:
        while not self._stop.is_set():
            self.tick(time.perf_counter())
            time.sleep(0.02)

    def tick(self, now: float) -> None:
        while True:
            try:
                kind, item = self._inputs.get_nowait()
            except queue.Empty:
                break
            try:
                self._handle(kind, item, now)
            except Exception as exc:  # noqa: BLE001
                log.exception("input failed")
                self.emit("error", where="decision", message=repr(exc))
        ep = self.episode
        if ep is not None:
            listening = bool(self.speech and self.speech.listening)
            if ep.speech is None and listening and now - ep.opened < self.opts.max_wait_s:
                ep.deadline = max(ep.deadline, now + 0.1)
            if now >= ep.deadline:
                self.episode = None
                self._decide(ep, now)
        if self.pending is not None and now > self.pending.expires:
            self.emit("pending", state="expired", **self.pending.as_dict())
            self.pending = None
        if now >= self._proactive_next:
            self._proactive_next = now + 1.0
            try:
                self._proactive_step(now)
            except Exception:  # noqa: BLE001 - suggestions are optional, the loop must go on
                log.exception("proactive check failed")

    def _handle(self, kind: str, item: Any, now: float) -> None:
        if kind == "speech":
            self._on_speech(item, now)
        elif kind == "wake":
            self._on_wake(item.get("source", "voice"), now)
        elif kind == "gesture":
            self._on_gesture(item, now)
        elif kind == "ui":
            self._on_ui(item, now)

    def _on_speech(self, s: SpeechInterpretation, now: float) -> None:
        self.last_transcript = {"text": s.text, "intent": s.intent, "source": s.source,
                                "asr_conf": round(s.asr_conf, 3), "conf": round(s.understanding_conf, 3),
                                "latency_ms": round(s.latency_ms), "command_probs": s.command_probs,
                                "target_probs": s.target_probs, "target_mode": s.target_mode,
                                "llm_error": s.llm_error}
        self.emit("transcript", **self.last_transcript)
        if not s.text or s.intent == "empty":
            return
        self.proactive.note_activity(now)
        from canvas_app.speech.live import only_wake_phrase, wake_word_in
        if s.source == "wake" or only_wake_phrase(s.text, self.opts.assistant_name):
            self._on_wake("voice", now)              # just "Hey Nova": wait for the request
            return
        called = wake_word_in(s.text, self.opts.assistant_name)
        if called and now >= self._wake_until:
            self._on_wake("voice", now)              # the live captions missed the name: wake now
        awake = called or now < self._wake_until
        self._wake_until = -math.inf                 # one request per call, like a phone assistant
        if self.assistant.answering:
            self.assistant.cancel()                  # the user talks over the answer: stop it
        if self.pending is not None and self._resolve_with_speech(s, now):
            return
        from canvas_app.assistant.chat import quiet_request
        quiet = quiet_request(s.text)
        if quiet is not None and not s.command_probs:
            self.set_proactive(not quiet)
            return
        if s.intent == "question":
            self.assistant.ask(s.text, self.user.name)
            return
        if s.intent == "other" and not s.command_probs and not s.target_probs:
            if awake or self._addressed(s.text, now):         # open conversation: small talk, anything
                self.assistant.ask(s.text, self.user.name)
            return
        if s.intent in ("confirm", "cancel", "choice"):
            if s.intent == "cancel":
                self.emit("toast", level="info", text="Nothing to cancel.")
            return
        if not s.command_probs and not s.target_probs:
            return
        ep = self.episode
        if ep is not None and ep.speech is None:
            ep.speech, ep.speech_t = s, now
            if ep.gesture is not None:
                ep.deadline = now
            return
        if ep is not None:
            self.episode = None
            self._decide(ep, now)
        self.episode = Episode(now, now + self.opts.speech_wait_s, speech=s, speech_t=now)

    WAKE_WINDOW_S = 8.0

    def _on_wake(self, source: str, now: float) -> None:
        """The assistant was called by name ("Hey Nova"). Like a phone assistant: stop talking,
        switch the system on if it was off (G_toggle, same as a wave) and listen for the request."""
        fresh = now >= self._wake_until
        self._wake_until = now + self.WAKE_WINDOW_S
        self.proactive.note_activity(now)
        if self.assistant.answering:
            self.assistant.cancel()
        if not self.toggle.on:
            self.toggle.set(True, now, source=source)
            self.emit("toggle", on=True, source=source)
        if fresh:
            self.emit("wake", source=source, name=self.opts.assistant_name, window_s=self.WAKE_WINDOW_S)

    def _answer(self, question: str) -> str:
        """Fallback answer when the language model is unavailable (never leave a question hanging)."""
        step = self.work.current_step()
        return ("I can't give a full answer right now. " +
                ((f"The current step is: {step['text']}" + (f", spec {step['spec']}." if step.get("spec") else "."))
                 if step else "All repair steps are complete."))

    def _on_gesture(self, g: GestureInput, now: float) -> None:
        self.emit("gesture", label=g.label, conf=round(g.conf, 3), hand=g.hand, source=g.source)
        self.proactive.note_activity(now)
        if g.label == "wave":
            y = float(np.mean([w[1] for w in g.wrist])) if g.wrist else 0.3
            if self.toggle.on_wave(now, y, True, g.conf, min_conf=0.6):
                self.emit("toggle", on=self.toggle.on, source="wave")
            return
        if g.label in ("thumbs_up", "thumbs_down"):
            if self.pending is not None and self.pending.kind in ("confirm", "suggest"):
                self._resolve_confirm(g.label == "thumbs_up", f"thumbs {'up' if g.label == 'thumbs_up' else 'down'}")
            return
        if g.label not in GESTURE_TO_COMMAND:
            return
        if self.pending is not None and self.pending.kind == "suggest":
            self._drop_suggestion()                  # the user moved on: their gesture wins
        if self.pending is not None:
            return                                   # finish the open question first
        ep = self.episode
        if ep is not None and ep.gesture is None:
            ep.gesture = g
            ep.deadline = now
            return
        if ep is not None:
            self.episode = None
            self._decide(ep, now)
        self.episode = Episode(now, now + self.opts.gesture_wait_s, gesture=g)

    def _on_ui(self, item: Dict[str, Any], now: float) -> None:
        self.proactive.note_activity(now)
        a = item.get("action")
        if a == "command":
            cmd, tgt = item.get("command"), item.get("target")
            spec = self.engine.commands.get(cmd)
            if spec is None:
                return
            if spec.operator_only and not self.operator_verified:
                self.emit("toast", level="warn", text="Only a verified technician can do that.")
                return
            self._execute(Candidate(cmd, tgt), "ui")
            return
        if self.pending is None:
            return
        if a == "confirm":
            self._resolve_confirm(True, "ui")
        elif a == "cancel":
            self._cancel_pending("ui")
        elif a == "choose" and item.get("index") is not None:
            self._choose(int(item["index"]), "ui")

    # ------------------------------------------------------------------ pending questions
    def _resolve_with_speech(self, s: SpeechInterpretation, now: float) -> bool:
        p = self.pending
        if s.intent == "cancel":
            self._cancel_pending("voice")
            return True
        if p.kind == "suggest":
            if s.intent == "confirm":
                self._resolve_confirm(True, "voice")
                return True
            self._drop_suggestion()                  # said something else: handle that instead
            return False
        if p.kind == "confirm":
            if s.intent == "confirm":
                self._resolve_confirm(True, "voice")
                return True
            return False
        if p.kind == "clarify":
            if s.intent == "choice" and s.choice:
                self._choose(s.choice, "voice")
                return True
            if s.target_probs:
                hit = [i for i, c in enumerate(p.options) if c.target and s.target_probs.get(c.target, 0) >= 0.5]
                if len(hit) == 1:
                    self._choose(hit[0] + 1, "voice")
                    return True
            if s.intent == "confirm" and p.options:
                self._choose(1, "voice")
                return True
            return False
        if p.kind == "ask_target":
            probs = s.target_probs
            if not probs and s.target_mode == "pointed":
                t_ref = s.deictic_time or now
                smp = self._sample_at(t_ref)
                if smp and smp.pointer:
                    probs = point_to_target_probs(smp.pointer, self.opts.pointer_sigma, self.targets())
            if probs:
                best = max(probs, key=probs.get)
                if probs[best] >= 0.6:
                    cmd = p.command or ""
                    self.pending = None
                    self._run_candidate(Candidate(cmd, best), "voice", confirmed=False)
                    return True
            return False
        return False

    def _resolve_confirm(self, yes: bool, how: str) -> None:
        p = self.pending
        if p is None or p.kind not in ("confirm", "suggest"):
            return
        self.pending = None
        if not yes:
            self.emit("pending", state="cancelled", how=how, **p.as_dict())
            return
        cand = p.options[0]
        if p.kind == "suggest":                      # accepted offer: still a normal command
            self.emit("pending", state="confirmed", how=how, **p.as_dict())
            self._run_candidate(cand, how, confirmed=False)
            return
        if self.engine.commands[cand.command].operator_only and not self.operator_verified:
            self.emit("toast", level="warn", text="Sign-off needs the verified technician in front of the camera.")
            return
        self.emit("pending", state="confirmed", how=how, **p.as_dict())
        self._execute(cand, how)

    def _choose(self, index: int, how: str) -> None:
        p = self.pending
        if p is None or not (1 <= index <= len(p.options)):
            return
        self.pending = None
        self.emit("pending", state="chosen", how=how, index=index, **p.as_dict())
        self._run_candidate(p.options[index - 1], how, confirmed=False)

    def _drop_suggestion(self) -> None:
        if self.pending is not None and self.pending.kind == "suggest":
            self.emit("pending", state="dropped", **self.pending.as_dict())
            self.pending = None

    def _cancel_pending(self, how: str) -> None:
        if self.pending is not None:
            self.emit("pending", state="cancelled", how=how, **self.pending.as_dict())
            self.pending = None

    def _run_candidate(self, cand: Candidate, how: str, confirmed: bool) -> None:
        """A chosen candidate still obeys operator-only and confirmation rules."""
        spec = self.engine.commands.get(cand.command)
        if spec is None:
            return
        if spec.operator_only and not self.operator_verified:
            self.emit("toast", level="warn", text="Only a verified technician can do that.")
            return
        if spec.destructive and not confirmed:
            now = time.perf_counter()
            dec = Decision("confirm", "needs confirmation", None, None, [], {}, {}, 0, 0, 0, 0, now)
            self.pending = Pending("confirm", dec, [cand], now, now + self.opts.pending_timeout_s)
            self.emit("pending", state="open", **self.pending.as_dict())
            return
        self._execute(cand, how)

    # ------------------------------------------------------------------ scoring
    def _sample_at(self, t: float) -> Optional[PointerSample]:
        if not self.history:
            return None
        best = min(self.history, key=lambda s: abs(s.t - t))
        return best if abs(best.t - t) < 0.5 else None

    def _decide(self, ep: Episode, now: float) -> Decision:
        s, g = ep.speech, ep.gesture
        targets = self.targets()
        # the moment the user referred to: "this"/"that" word time, else when the gesture fired
        if s is not None and s.deictic_time is not None:
            t_ref, ref_src = s.deictic_time, "deictic word"
        elif g is not None:
            t_ref, ref_src = g.t, "gesture"
        elif s is not None and s.words:
            t_ref, ref_src = s.words[0].start, "speech start"
        else:
            t_ref, ref_src = ep.opened, "episode"
        smp = self._sample_at(t_ref)

        evidence: Dict[str, ModalityEvidence] = {}
        if s is not None:
            cmd = s.command_probs
            tgt = None if s.target_mode == "pointed" else s.target_probs
            q = speech_quality(self.speech.snr_db if self.speech else None, s.asr_conf, s.understanding_conf)
            evidence["voice"] = voice_evidence(cmd, tgt, q, {"text": s.text, "source": s.source})
        use_pointer = smp is not None and smp.pointer is not None and (g is not None or smp.pointing)
        if g is not None or use_pointer:
            evidence["gesture"] = gesture_evidence(
                g.label if g else None, g.conf if g else 0.0, GESTURE_TO_COMMAND,
                smp.pointer if use_pointer else None, self.opts.pointer_sigma, 1.0, targets)
        if smp is not None and smp.gaze is not None and self.gaze_model is not None:
            evidence["gaze"] = gaze_evidence(smp.gaze, (self.gaze_model.sigma_x, self.gaze_model.sigma_y),
                                             targets, 1.0 if smp.face else 0.0)

        feats: Dict[str, float] = {
            "gesture_conf": g.conf if g and g.source == "model" else (g.conf if g else 0.0),
            "in_region": float(smp.wrist_in_region) if (smp and g) else 1.0,
            "face_present": float(smp.face) if smp else float(not self.opts.camera),
            "yaw_abs": abs(smp.yaw) if smp and smp.yaw is not None else (0.0 if not self.opts.camera else 90.0),
            "pitch_abs": abs(smp.pitch) if smp and smp.pitch is not None else (0.0 if not self.opts.camera else 90.0),
            "speech_cmd": float(bool(s and s.command_probs)),
            "asr_conf": s.asr_conf if s else 0.0,
        }
        if g is not None and g.times and g.wrist:
            feats.update(motion_features(g.times, g.wrist, g.hand_scale))
        intent = self.intent(feats)
        dec = self.engine.decide(evidence, targets, self.toggle.value, intent.value,
                                 self.operator_verified, now)

        info = {"ref": ref_src, "t_ref": t_ref, "speech": s.text if s else None,
                "gesture": {"label": g.label, "conf": round(g.conf, 3), "source": g.source} if g else None,
                "pointer": list(smp.pointer) if use_pointer and smp else None,
                "gaze": list(smp.gaze) if smp and smp.gaze else None,
                "intent": {"value": intent.value, "prob": round(intent.prob, 3), "reason": intent.reason,
                           "features": {k: round(float(v), 4) for k, v in feats.items()}},
                "evidence": {k: {"quality": round(v.quality, 3), "cmd": v.command_probs,
                                 "tgt": _top(v.target_probs)} for k, v in evidence.items()},
                "user": self.user.id, "verified": self.operator_verified, "mode": self.mode}
        payload = dec.as_dict() | {"info": info}
        for c in ("best", "runner_up"):
            if payload.get(c) and payload[c].get("target") in PARTS:
                payload[c]["target_name"] = PARTS[payload[c]["target"]].name
        self.last_decision = payload
        self.emit("decision", **payload)
        for hook in list(self.decision_hooks):
            try:
                hook(dec, info)
            except Exception:  # noqa: BLE001
                log.exception("decision hook failed")
        if self.mode != "demo":
            return dec

        if dec.kind == "execute" and dec.best:
            self._execute(dec.best.candidate, "fusion")
        elif dec.kind == "confirm" and dec.best:
            self.pending = Pending("confirm", dec, [dec.best.candidate], now, now + self.opts.pending_timeout_s)
            self.emit("pending", state="open", **self.pending.as_dict())
        elif dec.kind == "clarify":
            if dec.extra.get("ask") == "target":
                self.pending = Pending("ask_target", dec, [], now, now + self.opts.pending_timeout_s,
                                       command=str(dec.extra.get("command")))
            else:
                opts = [c.candidate for c in dec.ranked[:2]]
                self.pending = Pending("clarify", dec, opts, now, now + self.opts.pending_timeout_s)
            self.emit("pending", state="open", **self.pending.as_dict())
        elif dec.kind == "ignore" and dec.reason == "operator verification required":
            msg = ("Sign-off needs a verified technician. "
                   + ("Complete the face check." if self.user.can_sign_off else "Guests can't sign off."))
            self.emit("toast", level="warn", text=msg)
            if self.user.can_sign_off and self.user.id != "guest" and self.liveness is None and self.opts.camera:
                self.start_liveness()
        return dec

    def _execute(self, cand: Candidate, how: str) -> None:
        ok, msg = self.work.execute(cand.command, cand.target, self.user.name)
        self.proactive.note_activity(time.perf_counter())
        if ok and cand.command == "reset":
            self.proactive.reset()
        self.emit("action", ok=ok, command=cand.command, target=cand.target,
                  target_name=PARTS[cand.target].name if cand.target in PARTS else None,
                  message=msg, how=how, user=self.user.name)
        self.emit("workorder", **self.work.state())

    # ------------------------------------------------------------------ snapshot for the UI
    def snapshot(self) -> Dict[str, Any]:
        c = self.calib
        calib = None
        if c is not None:
            calib = {"phase": c["phase"], "elapsed": round(time.perf_counter() - c["t0"], 3),
                     "duration": c["duration"]}
        return {
            "t": time.time(), "fps": round(self.fps, 1), "mode": self.mode,
            "hands": self.hands_view, "face": self.face_view,
            "gaze": None if self.gaze_point is None else [round(self.gaze_point[0], 4), round(self.gaze_point[1], 4)],
            "gaze_sigma": None if self.gaze_model is None else [round(self.gaze_model.sigma_x, 4),
                                                                round(self.gaze_model.sigma_y, 4)],
            "gesture_probs": self.gesture_probs, "canned": self.canned_view,
            "gates": {"G_toggle": self.toggle.value, "intent_mode": self.intent.mode},
            "user": self.user_view(), "match_score": round(self.match_score, 3),
            "liveness": None if self.liveness is None else {"prompt": self.liveness.prompt,
                                                            "index": self.liveness.index,
                                                            "steps": self.liveness.steps},
            "enroll": None if self.enroll is None else {"progress": self.enroll.progress, "hint": self.enroll.hint},
            "calibration": calib,
            "recording": None if not self.recorder.recording else {
                "label": self.recorder.take.label, "hand": self.recorder.take.hand,
                "elapsed": round(time.perf_counter() - self.recorder.take.started, 2),
                "duration": self.recorder.take.duration},
            "speech": {"listening": bool(self.speech and self.speech.listening),
                       "processing": bool(self.speech and getattr(self.speech, "processing", False)),
                       "awake": time.perf_counter() < self._wake_until,
                       "snr_db": None if not self.speech or self.speech.snr_db is None else round(self.speech.snr_db, 1),
                       # live mic level 0..1 (-60 dBFS .. -10 dBFS): drives the voice animation
                       "level": round(min(1.0, max(0.0, (getattr(getattr(self.speech, "hub", None), "level_db",
                                                                 -120.0) + 60.0) / 50.0)), 3),
                       "ready": self.speech is not None},
            "episode": None if self.episode is None else {
                "speech": self.episode.speech.text if self.episode.speech else None,
                "gesture": self.episode.gesture.label if self.episode.gesture else None},
            "pending": None if self.pending is None else self.pending.as_dict(),
            "assistant": {"name": self.opts.assistant_name, "answering": self.assistant.answering,
                          "proactive": self.opts.proactive and not self.proactive.muted},
        }


def _top(d: Optional[Dict[str, float]], k: int = 3) -> Optional[Dict[str, float]]:
    if not d:
        return None
    return {key: round(v, 3) for key, v in sorted(d.items(), key=lambda kv: kv[1], reverse=True)[:k]}
