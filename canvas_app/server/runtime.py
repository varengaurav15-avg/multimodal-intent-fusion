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

import json
import logging
import math
import queue
import re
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
from canvas_app.perception.lock import PointLock, part_under
from canvas_app.gating.gates import EngagementToggle, IntentGate, motion_features
from canvas_app.maintenance.scenario import (COMMANDS, asr_prompt, GESTURE_TO_COMMAND, PARTS, TAP_GESTURE, TOOLS, WorkOrder,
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
    start_engaged: bool = True               # G_toggle starts ON (a wave turns it on; the UI switch off)
    pointer_sigma: float = 0.045             # hand-pointer uncertainty, screen fraction
    gesture_wait_s: float = 0.9              # how long a gesture waits for speech
    speech_wait_s: float = 0.25              # how long speech waits for a gesture
    max_wait_s: float = 4.0                  # while the user is still talking
    pending_timeout_s: float = 10.0
    assistant_name: str = "Nova"             # saying the name always reaches the assistant
    wake_word: bool = True                   # speech counts only after "Hey Nova" (or answering a question)
    proactive: bool = True                   # the assistant may speak up on its own
    cloud: bool = True                       # Nova uses Claude in the cloud when reachable (local model otherwise)
    learning: bool = True                    # self-learning from use (selflearn/); only when logging is on
    suggestion_timeout_s: float = 12.0
    job_file: Optional[Path] = None          # the work order is saved here after every change and
                                             # resumed from it at start (None = not saved: tests)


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
    frames: List[np.ndarray] = field(default_factory=list)   # landmarks per frame (self-learning clips)
    aspect: float = 4 / 3



# jaw + lower lip only: measured 12 Dec on the demo laptop, a silent face in view moves these by ~0.01
# (p90 - p10), while mouthPucker / mouthFunnel jump 0-0.69 with no speech at all
MOUTH_CHANNELS = ("jawOpen", "mouthLowerDownLeft", "mouthLowerDownRight")


def mouth_openness(blendshapes: Dict[str, float]) -> Optional[float]:
    """One number for how open / shaped-for-speech the mouth is (MediaPipe face blendshapes)."""
    vals = [blendshapes.get(k) for k in MOUTH_CHANNELS]
    if vals[0] is None:
        return None
    return float(sum(v for v in vals if v is not None))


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
    mouth: Optional[float] = None            # how open the mouth is (face blendshapes), for the lip check
    hover: Optional[str] = None              # the highlighted part under the pointing finger (sticky, demo)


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
    followup: Optional[Tuple[str, str]] = None   # (fault, request): an agent job to carry on after "yes"

    def as_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "command": self.command,
                "options": [{"command": c.command, "target": c.target,
                             "target_name": PARTS[c.target].name if c.target in PARTS else None}
                            for c in self.options],
                "expires_in": round(max(0.0, self.expires - time.perf_counter()), 1),
                "episode": self.decision.episode_id}


# After a gesture is acted on, other trained gestures are ignored this long (either hand). Live, the
# hand coming back from a loop read as a swipe, and both hands fired at once: two actions per gesture.
GESTURE_COOLDOWN_S = 1.0

# Face ID hysteresis. Accepting a person needs score >= 0.45 (security/face_id.py); once signed in they
# stay while their own score is >= FACE_KEEP_SCORE and still the best, and Guest takes over only after
# FACE_GUEST_FRAMES identifications in a row (~0.2 s apart). Back within FACE_RETURN_S: same session
# (face check result and conversation kept).
FACE_KEEP_SCORE = 0.30
FACE_GUEST_FRAMES = 12
FACE_RETURN_S = 30.0
FACE_STRICT_S = 3.0      # sign-off / reset need a full-strength match of the user this recently
# The relaxed keep-score only holds for this long after the last full-strength match (security review,
# 18 Dec): a different person scoring >= 0.30 can't inherit the session (name, memories) indefinitely.
FACE_KEEP_WINDOW_S = 20.0
# When the keyword parser and the LLM agree on a command, the words were heard well enough even if
# Whisper's own word confidence is low (11 Dec: "Undo. Undo." at 0.44 fell under the signal gate).
AGREED_ASR_FLOOR = 0.7
PAUSED_HINT_EVERY_S = 6.0
CALL_HINT_EVERY_S = 20.0                       # "Start with Hey Nova" toast at most this often


from canvas_app.perception.hands import is_pointing  # noqa: E402  (re-exported: tests import it here)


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
        self.job_resumed = self._load_job()
        self.store = ProfileStore()
        self.db = self.store.db                    # data/app.db (core/db.py); None = files only
        self.eventlog: Optional[EventLog] = EventLog(db=self.db) if self.opts.log else None
        # hand/cursor trace at ~15 Hz (logs/trace_<session>.jsonl), to diagnose how pointing feels
        self._trace_fh = None
        self._trace_n = 0
        if self.eventlog is not None:
            try:
                self._trace_fh = open(self.eventlog.dir / f"trace_{self.eventlog.session}.jsonl", "a",
                                      encoding="utf-8", buffering=1 << 16)
            except OSError:
                self._trace_fh = None

        self.mode = "demo"                         # demo | test
        self.decision_hooks: List[Callable[[Decision, Dict[str, Any]], None]] = []
        self.target_override: Optional[List[Target]] = None
        self._ui_targets: Optional[List[Target]] = None
        self._ui_targets_t = 0.0

        self.history: Deque[PointerSample] = deque(maxlen=300)   # ~10 s at 30 fps
        self._lock_hist: Deque[Tuple[float, Optional[str]]] = deque(maxlen=200)   # (t, locked part) changes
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
        self._last_part: Tuple[Optional[str], float] = (None, 0.0)   # last part acted on, when
        self._strict_seen_t = -math.inf          # last full-strength Face ID match of the signed-in user
        self._left: Dict[str, Tuple[float, bool]] = {}   # user -> (when they were last replaced, were they live)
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
        from canvas_app.assistant.tools import tool_specs
        from canvas_app.speech.understanding import KeywordParser
        self._kw = KeywordParser(COMMANDS)          # command words in a request (multi-step, agent checks)
        self._agent_skips: Dict[str, int] = {}       # next/previous step calls per agent request
        # agent: Nova can carry out what it is asked (assistant/tools.py), under the same rules as voice
        # Nova's brain: Claude in the cloud when it is reachable and set up, else the local model;
        # names of enrolled people never leave the laptop (assistant/cloud.py)
        from canvas_app.assistant.cloud import BrainLLM, CloudChain, CloudLLM, make_redactor
        from canvas_app.assistant.free_cloud import FreeCloudLLM
        self.cloud = None
        if self.opts.cloud:      # Claude (paid key), then a free-tier open model (free key), then local
            redact = make_redactor(self._private_names)
            self.cloud = CloudChain([CloudLLM(redact=redact), FreeCloudLLM(redact=redact, slot="2"),
                                     FreeCloudLLM(redact=redact)])
        self.brain = BrainLLM(self.cloud, self._llm)
        # live outside information (weather, news, web search): only when the cloud is allowed (--no-cloud = none)
        from canvas_app.assistant.web import WebTools, web_tool_specs
        self.web = WebTools(redact=make_redactor(self._private_names)) if self.opts.cloud else None
        if self.web is not None and self.opts.camera:
            self.web.warm_in_background()           # the live app only (tests run without a camera)
            threading.Thread(target=self._weather_keeper, daemon=True, name="weather-keeper").start()
        specs = tool_specs(COMMANDS, list(PARTS)) + (web_tool_specs() if self.web else [])
        # self-learning (selflearn/): Nova's memory, misheard words, gesture clips and outcomes from use
        self._aspect = 4 / 3
        self._location: Optional[Tuple[float, float, float]] = None     # shared by the user, this visit only
        self._location_denied = False
        self._location_ready = threading.Event()
        self._weather_waiting: Optional[float] = None    # a weather answer waits for the location prompt
        self._setup_learning()
        from canvas_app.selflearn.memory import memory_tool_specs
        specs += memory_tool_specs()
        self.assistant = Assistant(lambda: self.brain, self._facts, self.emit, self._answer, name=self.opts.assistant_name,
                                   tools=specs, tool_runner=self._tool, general_fn=self._is_general,
                                   brief_facts_fn=self._brief_facts)
        self.proactive = ProactiveMonitor(name=self.opts.assistant_name, wake_word=self.opts.wake_word)
        self._proactive_next = 0.0
        self._proactive_id = 0
        self._reminders: List[Tuple[float, str, str]] = []   # (due perf_counter time, what, spoken), sorted
        self._rem_lock = threading.Lock()                  # set from the assistant's thread, fired by tick
        self._focus_state: Tuple[Optional[str], float] = (None, 0.0)
        self.lock = PointLock()                    # point at a part ~0.6 s: it stays the target
        from canvas_app.perception.grab import TwoHandGrab
        self.grab = TwoHandGrab()                  # two open hands hold the 3-D view (zoom / turn / tilt)
        self._grab_hint_t = -math.inf
        self._last_gesture_t = -math.inf           # last gesture acted on (cooldown)
        self._paused_hint_t = -math.inf            # last "the system is paused" hint
        self._call_hint_t = -math.inf              # last "start with Hey Nova" hint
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
        if self.eventlog is not None and type_ not in ("calibration_dot", "partial", "view_move"):
            try:
                self.eventlog.log(type_, **payload)
            except Exception:  # noqa: BLE001 - logging must never break the demo
                pass
        learn = getattr(self, "learn", None)
        if learn is not None and type_ in ("pending", "action"):
            try:
                learn.on_event(type_, payload, time.perf_counter())
            except Exception:  # noqa: BLE001 - learning must never break the demo
                log.exception("self-learning (event) failed")

    DARK_MEAN = 4.0          # mean brightness (0-255) below this = no picture (shutter, camera key, blocked)
    DARK_FOR_S = 3.0

    def _check_dark(self, frame: Any, t: float) -> None:
        """19 Dec: the camera opened but sent only black frames (MSI webcam key / shutter): every check said
        "camera ok" and nothing worked. Now the start screen says so, and how to fix it."""
        if int(t * 2) == getattr(self, "_dark_tick", None):
            return                                   # twice a second is plenty
        self._dark_tick = int(t * 2)
        try:
            mean = float(frame[::16, ::16].mean())
        except Exception:  # noqa: BLE001
            return
        cam = self.preflight.get("camera", {})
        if mean < self.DARK_MEAN:
            if getattr(self, "_dark_since", None) is None:
                self._dark_since = t
            if t - self._dark_since >= self.DARK_FOR_S and cam.get("status") != "warn":
                self._cam_ok_detail = cam.get("detail", "")
                self._pf("camera", "warn", "picture is black: open the camera shutter, press the camera key "
                                           "(Fn+F6 on MSI) or close other apps using the camera")
        else:
            self._dark_since = None
            if cam.get("status") == "warn" and "black" in cam.get("detail", ""):
                self._pf("camera", "ok", getattr(self, "_cam_ok_detail", "") or "picture back")

    def _pf(self, key: str, status: str, detail: str = "") -> None:
        self.preflight[key] = {"status": status, "detail": detail}
        self.emit("preflight", key=key, status=status, detail=detail)

    # ------------------------------------------------------------------ startup
    def start(self) -> None:
        """Load everything (slow parts in background threads) and start the loops."""
        self._spawn(self._decision_loop, "decisions")
        self._pf("engine", "ok", f"{len(COMMANDS)} commands, {len(PARTS)} parts")
        self._pf("intent_gate", "ok", self.intent.mode)
        if self.cloud is not None:
            from canvas_app.assistant.cloud import describe
            self._pf("assistant_brain", *describe(self.cloud))
            self.cloud.watch(lambda: self._pf("assistant_brain", *describe(self.cloud)))
        self._pf("weights", "ok", "learned (trial data)" if self.learned_weights else "rule: base x input quality")
        self._pf("learning", "ok" if self.learn is not None else "off",
                 "learns from use: hand points and words, kept on this laptop" if self.learn is not None
                 else "off (nothing kept from use)")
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
        if self._trace_fh is not None:
            try:
                self._trace_fh.close()
            except OSError:
                pass
            self._trace_fh = None

    def _load_speech(self) -> None:
        from canvas_app.speech.service import SpeechService
        self._pf("speech", "loading", "Whisper, Vosk and the local LLM")
        svc = SpeechService(COMMANDS, vocabulary() + [self.opts.assistant_name.lower()], self.targets,
                            self.work.context_text,
                            lambda: self.pending is not None, use_whisper=self.opts.use_whisper,
                            use_llm=self.opts.use_llm, whisper_model=self.opts.whisper_model,
                            wake_name=self.opts.assistant_name,
                            asr_prompt=asr_prompt(self.opts.assistant_name))
        svc.speaker_activity_fn = self.lip_activity
        svc.facing_fn = self.facing_screen
        svc.called_fn = lambda t_start: t_start < self._wake_until     # just called: never "someone else"
        if self.opts.wake_word:
            svc.listen_gate_fn = self.speech_open
        # the agent only in the demo scene: trial speech must go through the scored fusion path
        svc.agent_fn = lambda: self.assistant.agent_mode and self._llm() is not None and self.mode == "demo"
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
                self._inputs.put(("speech", interp))
            except queue.Empty:
                pass
            # always, not only after a result: dropped speech produces no result, and its asr events
            # waited for the next accepted utterance (12 Dec log: out of order by up to 2.5 hours)
            try:
                while True:
                    tr = self.speech.transcripts.get_nowait()
                    self.emit("asr", **tr)
                    if tr.get("missed_call"):
                        self._inputs.put(("struggle", {"kind": "not_called"}))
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
                if self._mic_open():           # wake-word mode: no captions of room talk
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
        x0, y0, x1, y1 = TRACKING.intent_region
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
            self._aspect = frame.shape[1] / max(1, frame.shape[0])
            self._check_dark(frame, t)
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
            if face_ok:
                sample.mouth = mouth_openness(self.face.blendshapes)
            self.history.append(sample)
            self._lock_step(sample)
            self._trace(sample, hands)

            # gestures: learned model, MediaPipe canned (static + thumbs), wave
            if self.recognizer is not None and not self.recorder.recording:
                for ev in self.recognizer.update(hands, t):
                    self._inputs.put(("gesture", GestureInput(ev.label, ev.confidence, ev.hand, ev.t_fired,
                                                              "model", ev.times, ev.wrist, ev.hand_scale,
                                                              getattr(ev, "frames", []), self._aspect)))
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
                self._grab_step(hands, t)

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

    GAZE_MAX_ERROR = 0.14    # calibration check error ("ok" or better); worse = gaze not used (19 Dec)

    def gaze_trusted(self) -> bool:
        """Gaze counts only after a calibration that passed its check (18 Dec live: a "poor" one, error 0.41
        of the screen, still carried 37% of a decision's weight and picked parts the user wasn't looking at)."""
        m = self.gaze_model
        err = getattr(m, "check_error", None) if m is not None else None
        return err is not None and err < self.GAZE_MAX_ERROR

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
        cur = self.user.id
        if res.user is not None and res.user == cur:
            self._strict_seen_t = t                # full-strength match: needed for sign-off / reset
        if (uid == "guest" and cur != "guest" and res.scores.get(cur, 0.0) >= FACE_KEEP_SCORE
                and t - self._strict_seen_t <= FACE_KEEP_WINDOW_S
                and max((v for k, v in res.scores.items() if k != cur), default=0.0) < res.scores[cur]):
            # the signed-in person, seen a little worse (light, angle): keep them. Live (12 Dec) Gaurav
            # scored 0.21-0.62 against a 0.45 accept line and flipped to Guest and back every few
            # seconds, which restarted the face check each time and blocked sign-off.
            uid = cur
        if uid == self._cand_user:
            self._cand_count += 1
        else:
            self._cand_user, self._cand_count = uid, 1
        need = 2 if uid != "guest" else FACE_GUEST_FRAMES   # switching to guest needs longer evidence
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
        now = time.perf_counter()
        if prev != "guest":
            self._left[prev] = (now, self.user_live)
        left_t, _ = self._left.get(profile.id, (-math.inf, False))
        back = profile.id != "guest" and now - left_t < FACE_RETURN_S   # same person, looked away briefly
        # the face check (liveness) is never carried over: a photo shown right after the person left
        # must not inherit it. Only the conversation is kept for someone back within FACE_RETURN_S.
        self.user, self.user_live = profile, False
        self.liveness = None
        if not back:
            self.assistant.reset()                   # a new person: a new conversation
            if profile.id == "guest":
                self.memory.new_guest()
            self._location, self._location_denied = None, False     # someone else: ask them again
        if profile.id != "guest":
            self.store.touch(profile.id)
            self.load_user_gaze(profile.id)
            self._load_user_gestures(profile.id)
            if not self.user_live:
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
        if not self.opts.camera:
            return True
        now = time.perf_counter()
        # the relaxed keep-score (FACE_KEEP_SCORE) only stops the Guest flicker on screen; privileged
        # actions need a full-strength identification (>= accept threshold) of this user just now
        return now - self._face_last_seen < 2.0 and now - self._strict_seen_t < FACE_STRICT_S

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
        self._lock_step(s)

    def ui_resolve(self, action: str, index: Optional[int] = None) -> None:
        self._inputs.put(("ui", {"action": action, "index": index}))

    def ui_command(self, command: str, target: Optional[str] = None, how: str = "ui") -> None:
        """Touch / mouse fallback from the UI (or a pinch-tap on a part or chip): executes directly
        (still checks operator rules). `how` is logged with the action ("ui" | "pinch")."""
        self._inputs.put(("ui", {"action": "command", "command": command, "target": target,
                                 "how": how if how in ("ui", "pinch") else "ui"}))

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

    def _private_names(self) -> List[str]:
        """Names of enrolled people (and their first names): replaced before text goes to the cloud."""
        names: List[str] = []
        try:
            for p in list(self.store.profiles.values()):
                n = str(getattr(p, "name", "") or "")
                names += [n] + n.split()
            n = str(getattr(self.user, "name", "") or "")
            if n and n.lower() not in ("guest", "the technician"):
                names += [n] + n.split()
        except Exception:  # noqa: BLE001
            pass
        return [n for n in names if n.lower() not in ("guest", "the", "technician")]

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
        if self.lock.part in PARTS:
            text += f"\nLocked part (the user pointed at it; 'this' / 'it' means it): {PARTS[self.lock.part].name}."
        rem = self.reminders_text(time.perf_counter())
        text += f"\nReminders set: {rem}." if rem else "\nNo reminders set."
        if self.user.id != "guest":
            text += ("\nFace check: passed this session (verified technician if the role allows sign-off)."
                     if self.user_live else "\nFace check: not passed yet this session (sign-off needs it).")
        mem = self.memory.facts(self.user.id, self.user.name)
        if mem:
            text += "\n" + mem
        last = self.last_decision
        if last and time.perf_counter() - float(last.get("t", 0.0)) < 300.0:
            from canvas_app.assistant.chat import decision_text
            text += "\n" + decision_text(last)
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
            pt = (smp.pointer if smp.pointing else None) or (smp.gaze if self.gaze_trusted() else None)
            pid = part_under(pt, self.targets())
        if pid != self._focus_state[0]:
            self._focus_state = (pid, now)
        return pid, (now - self._focus_state[1]) if pid else 0.0

    def _trace(self, smp: PointerSample, hands: Sequence[Any]) -> None:
        """Every 2nd frame: where each hand and its cursor are, what the pointer is over, the lock."""
        self._trace_n += 1
        if self._trace_fh is None or self._trace_n % 2:
            return
        try:
            hover = self.lock.hover.part if smp.pointing else None
            row = {"t": round(smp.t, 3), "ptr": [round(v, 4) for v in smp.pointer] if smp.pointer else None,
                   "pointing": smp.pointing, "hover": hover, "lock": self.lock.part,
                   "dwell": round(self.lock.progress(smp.t)[1], 2), "face": smp.face,
                   "hands": [{"h": h.handedness[0], "wrist": [round(float(h.landmarks[0, 0]), 3),
                                                              round(float(h.landmarks[0, 1]), 3)],
                              "cur": [round(float(v), 4) for v in h.cursor]} for h in hands]}
            self._trace_fh.write(json.dumps(row) + "\n")
        except Exception:  # noqa: BLE001 - diagnostics must never break perception
            self._trace_fh = None

    def _lock_step(self, smp: PointerSample) -> None:
        """Point at a part for a moment and it stays chosen (see perception/lock.py). Demo only:
        the test canvas measures raw pointing, so no lock there."""
        if self.mode != "demo":
            if self.lock.clear():
                self.emit("lock", part=None, name=None)
            return
        if self.lock.update(smp.t, smp.pointer, smp.pointing, self.targets()):
            pid = self.lock.part
            self.emit("lock", part=pid, name=PARTS[pid].name if pid in PARTS else pid)
            self._aim_hint(smp.t)
        smp.hover = self.lock.hover.part if smp.pointing else None
        if not self._lock_hist or self._lock_hist[-1][1] != self.lock.part:
            self._lock_hist.append((smp.t, self.lock.part))

    AIM_CHANGES, AIM_WINDOW_S, AIM_HINT_EVERY_S = 4, 10.0, 60.0

    def _aim_hint(self, t: float) -> None:
        """The lock keeps jumping between neighbours (small parts like fan blades): suggest an easier way."""
        times = getattr(self, "_lock_change_times", [])
        times = [x for x in times if t - x <= self.AIM_WINDOW_S] + [t]
        self._lock_change_times = times
        if len(times) >= self.AIM_CHANGES and t - getattr(self, "_aim_hint_t", -math.inf) >= self.AIM_HINT_EVERY_S:
            self._aim_hint_t = t
            name = self.opts.assistant_name
            self.emit("toast", level="info", text=f"Small parts are hard to hit: zoom in (two open hands, or "
                                                  f"\u201cHey {name}, zoom in\u201d), or just say the part, "
                                                  f"like \u201cHey {name}, fan blade 7\u201d.")

    def _lock_at(self, t: float) -> Optional[str]:
        """The part that was locked at time t (from the lock history)."""
        part = None
        for ts, pid in self._lock_hist:
            if ts > t:
                break
            part = pid
        return part if self._lock_hist and self._lock_hist[0][0] <= t else self.lock.part

    def _lock_target(self, s: Optional[SpeechInterpretation], smp: Optional[PointerSample],
                     targets: Sequence[Target], at: Optional[float] = None) -> Optional[str]:
        """The locked part, if it should be this episode's pointing target: not when the words name
        a part, and not when the hand is pointing at a different part right now (for a gesture: at the
        moment `at` the gesture started, with the lock as it was then)."""
        pid = self._lock_at(at) if at is not None else self.lock.part
        if pid is None or self.mode != "demo" or not any(t.id == pid for t in targets):
            return None
        if s is not None and s.target_probs and s.target_mode != "pointed":
            return None
        live = self._hover_of(smp, targets)
        return pid if live in (None, pid) else None

    @staticmethod
    def _lit_wins(lit: str, probs: Dict[str, float], targets: Sequence[Target]) -> bool:
        """Pointing at a highlighted (not locked) part: does it override the cursor's probabilities?
        Only when the cursor maths prefers a BIGGER part than the lit one: a small part drawn on top of
        a big one (12 Dec: EGT probe 2 lit, the HP turbine's centre nearer, the turbine inspected).
        Between same-size neighbours the probabilities stay, so a point between two blades still asks."""
        top = max(probs, key=probs.get)
        if top == lit:
            return False
        r = {t.id: t.r for t in targets}
        return lit in r and top in r and r[top] > 1.1 * r[lit]

    def _hover_of(self, smp: Optional[PointerSample], targets: Sequence[Target]) -> Optional[str]:
        """The part the pointing finger was on in sample smp: the highlighted (sticky) one, so what is
        lit is what acts. 12 Dec: EGT probe 2 was lit and locked, but the raw nearest-part test said
        HP turbine at the gesture's start, refused the lock and inspected the turbine twice."""
        if smp is None or not smp.pointing:
            return None
        if smp.hover is not None and any(t.id == smp.hover for t in targets):
            return smp.hover
        return part_under(smp.pointer, targets)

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
            if (ep.speech is None and ep.gesture is not None and self.grab.state.arming > 0.0
                    and now - ep.opened < self.GRAB_DROP_S):
                ep.deadline = max(ep.deadline, now + 0.1)    # both hands are coming up to hold the engine
            if now >= ep.deadline:
                self.episode = None
                self._decide(ep, now)
        if self.pending is not None and now > self.pending.expires:
            self.emit("pending", state="expired", **self.pending.as_dict())
            self.pending = None
        try:
            self._reminder_step(now)                   # asked for by the user: also while muted
            if self.learn is not None:
                self.learn.tick(now)                       # decisions not undone in time count as right
        except Exception:  # noqa: BLE001 - never stop the loop
            log.exception("reminder failed")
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
        elif kind == "grab_start":
            self._on_grab_start(float(item))
        elif kind == "struggle":
            what = str(item.get("kind"))
            self.proactive.note_struggle(what, now)
            if what == "not_called" and now - self._call_hint_t >= CALL_HINT_EVERY_S:
                # the person in front gave an order without the name: a silent hint at once (the spoken
                # coach tip only comes the second time)
                self._call_hint_t = now
                name = self.opts.assistant_name
                self.emit("toast", level="info", text=f"Look at the screen when you speak, or start with \u201cHey {name}\u201d.")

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
        # addressed to the assistant: called by name, right after a call, typed, or routed to the agent
        awake = called or now < self._wake_until or s.source in ("agent", "typed/agent")
        self._wake_until = -math.inf                 # one request per call, like a phone assistant
        if self.assistant.answering:
            self.assistant.cancel()                  # the user talks over the answer: stop it
        if self.pending is not None and not self.answers_pending(s.t_start):
            if s.intent in ("confirm", "cancel", "choice"):
                return                               # said before the question: not an answer to it
        elif self.pending is not None and self._resolve_with_speech(s, now):
            return
        from canvas_app.assistant.chat import quiet_request
        quiet = quiet_request(s.text)
        if quiet is not None and not s.command_probs:
            self.set_proactive(not quiet)
            return
        from canvas_app.assistant.chat import is_help_request
        if s.intent == "question" or (is_help_request(s.text) and not s.command_probs):
            self._ask(s.text, read_only=True)       # a question never changes anything
            return
        if s.intent == "command" and self.assistant.agent_mode and self.mode == "demo" and self._multi_step(s.text):
            # "tighten bolt 4 and then mark it": several actions in one request: the agent does them in order
            self._ask(s.text)
            return
        if s.intent == "other" and not s.command_probs and not s.target_probs:
            # open conversation (small talk, anything). With the wake word, only when called: speech heard
            # only because a question was open is an answer or nothing (17 Dec: "I should still have it
            # somewhere here", said facing the screen while Nova's offer was open, made the agent act)
            if awake or (not self.opts.wake_word and self._addressed(s.text, now)):
                self._ask(s.text)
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

    def _multi_step(self, text: str) -> bool:
        from canvas_app.speech.understanding import LATER_WORDS, fix_misheard, normalise_text, strip_call
        toks = strip_call(normalise_text(fix_misheard(text)), self.opts.assistant_name.lower())
        cmds = self._kw.all_commands(toks)
        joined = " " + " ".join(toks) + " "
        # a second step, or something only the agent can do (X-ray, notes) next to a command
        agent_only = (" x ray ", " xray ", " note ", " notes ", " report ")
        if set(toks) & LATER_WORDS:
            return True                          # "remind me in 5 minutes to check bolt 4": later, not now
        return len(cmds) >= 2 or (len(cmds) == 1 and any(w in joined for w in (" then ", " after that ", " and also ")
                                                         + agent_only))

    # ------------------------------------------------------------------ faster answers (17 Dec)
    # strong part words only: "high", "low", "pressure", "temperature", "case", "fan"... are everyday words
    WEAK_PART_WORDS = {"high", "low", "pressure", "temperature", "case", "fan", "nose", "plug", "stage", "housing",
                       "intake", "cone"}
    JOB_WORDS = {"fault", "faults", "faulty", "step", "steps", "job", "engine", "torque", "part", "parts", "repair",
                 "procedure", "sensor", "sensors", "reading", "readings", "next", "previous", "sign", "signoff",
                 "status", "report", "note", "notes", "xray", "ray", "view", "explode", "exploded", "zoom", "rotate",
                 "turn", "help", "lost", "this", "that", "these", "those", "them", "fix", "check", "carry",
                 "continue", "start", "finish", "done", "limit", "limits", "warning", "warnings", "safety", "spec",
                 "specs", "manual", "task", "tasks", "tf", "turbofan", "should", "progress", "left", "remaining",
                 "update", "order", "screen", "app", "gesture", "gestures", "point", "pointing", "locked", "wrong",
                 "it", "sort", "handle", "deal", "proceed", "care", "go", "do", "doing", "work", "working"}
    # the short prompt is for questions and small talk; anything else may be an order ("sort it out")
    GENERAL_START = {"who", "what", "whats", "when", "where", "why", "how", "hows", "which", "whose", "is",
                     "are", "was", "were", "can", "could", "would", "will", "does", "did", "tell", "explain",
                     "define", "hi", "hello", "hey", "thanks", "thank", "good", "morning", "evening", "nice"}

    def _job_vocab(self) -> set:
        vocab = getattr(self, "_job_vocab_cache", None)
        if vocab is None:
            from canvas_app.speech.understanding import normalise_text
            vocab = set(self.JOB_WORDS) | set(self._kw.cmd_words)
            for p in PARTS.values():
                for label in (p.name,) + tuple(getattr(p, "aliases", ()) or ()):
                    vocab |= {w for w in normalise_text(label) if not w.isdigit()}
            vocab -= self.WEAK_PART_WORDS
            vocab |= {w + "s" for w in vocab}
            self._job_vocab_cache = vocab
        return vocab

    def _about_job(self, text: str) -> bool:
        """Does the text touch the engine, the job or the app? When unsure: yes (the full prompt)."""
        from canvas_app.assistant.chat import is_help_request
        from canvas_app.speech.understanding import fix_misheard, normalise_text, strip_call
        if is_help_request(text or ""):
            return True
        toks = strip_call(normalise_text(fix_misheard(text or "")), self.opts.assistant_name.lower())
        return bool(set(toks) & self._job_vocab() or self._kw.all_commands(toks)
                    or any(t.isdigit() for t in toks))

    def _is_general(self, text: str) -> bool:
        """For the short prompt: demo scene, a question or small talk, and nothing in the words about the
        engine, the job or the app."""
        if self.mode != "demo" or self._about_job(text):
            return False
        from canvas_app.speech.understanding import normalise_text, strip_call
        toks = strip_call(normalise_text(text or ""), self.opts.assistant_name.lower())
        return bool(toks) and (toks[0].replace("'", "") in self.GENERAL_START or (text or "").strip().endswith("?"))

    def _brief_facts(self) -> str:
        """The facts for the short prompt: who, when, what Nova remembers, reminders."""
        role = getattr(self.user, "role", "guest")
        lines = [f"Signed in: {self.user.name} ({role}). Local time {time.strftime('%H:%M')}, "
                 f"{time.strftime('%A')} {time.localtime().tm_mday} {time.strftime('%B %Y')}."]
        mem = self.memory.facts(self.user.id, self.user.name)
        if mem:
            lines.append(mem)
        rem = self.reminders_text(time.perf_counter())
        if rem:
            lines.append(f"Reminders set: {rem}.")
        return "\n".join(lines)

    def _ask(self, text: str, read_only: bool = False) -> None:
        """Hand a request to Nova; weather and news are answered by the app itself when they are plain."""
        quick = self._quick_for(text)
        extra: Dict[str, Any] = {"quick": quick} if quick is not None else {}
        if read_only:
            extra["read_only"] = True
        self.assistant.ask(text, self.user.name, **extra)

    def _quick_for(self, text: str) -> Optional[Callable[[], Optional[str]]]:
        from canvas_app.assistant import quick
        web = getattr(self, "web", None)
        if web is None or self.mode != "demo" or self._about_job(text):
            return None
        k = quick.kind(text)
        if k == "weather":
            return lambda: self._quick_weather(web, text)
        if k == "news":
            return lambda: self._quick_news(web, text)
        return None

    QUICK_LOCATION_WAIT_S = 1.0

    def _quick_weather(self, web: Any, text: str) -> Optional[str]:
        """Runs in the answer's thread. None = let the model answer (the look-up failed)."""
        from canvas_app.assistant import quick
        from canvas_app.assistant.free_cloud import user_env
        place = quick.place_in(text)
        w = None
        if place:
            w, _ = web.weather_data(place)
            if w is None:
                return None                  # unknown place or no internet: the model says what happened
        else:
            loc = self._location_now(self.QUICK_LOCATION_WAIT_S)
            city = "" if loc else (quick.remembered_city(self.memory.facts(self.user.id, self.user.name))
                                   or user_env("NOVA_CITY"))
            if loc:
                w, _ = web.weather_data(lat=loc[0], lon=loc[1])
            elif city:
                w, _ = web.weather_data(city)
            elif not self._location_denied:
                self._weather_waiting = time.perf_counter()     # the weather follows once allowed
                return ("To tell you the weather here, allow location in the prompt at the top left of the "
                        "screen, or tell me your city.")
            else:
                name = self.opts.assistant_name
                return f"Which city are you in? Say, for example: Hey {name}, weather in Bengaluru."
            if w is None:
                return None
        return quick.spoken_weather(w, quick.day_of(text)) or None

    def _quick_news(self, web: Any, text: str) -> Optional[str]:
        from canvas_app.assistant import quick
        topic = quick.topic_in(text)
        titles, _ = web.headlines(topic)
        if titles is None:
            return None
        if not titles:
            return f"I found no news about {topic} from the last two days." if topic else None
        return quick.spoken_news(titles, topic) or None

    def _location_now(self, wait_s: float) -> Optional[Tuple[float, float]]:
        """The browser's location if the user shared it (asks once per visit; waits at most wait_s)."""
        loc = self._location
        if loc is not None and time.perf_counter() - loc[2] <= self.LOCATION_KEEP_S:
            return loc[0], loc[1]
        if self._location_denied:
            return None
        self._location_ready.clear()
        self.emit("location_request", reason="weather")
        self._location_ready.wait(wait_s)
        loc = self._location
        return (loc[0], loc[1]) if loc is not None else None

    # ------------------------------------------------------------------ self-learning
    def _setup_learning(self) -> None:
        from canvas_app.selflearn.memory import NovaMemory
        on = bool(self.opts.learning and self.opts.log)
        learned = PROJECT_ROOT / "data" / "learned"
        self.memory = NovaMemory(learned / "memory.json" if on else None)
        self.learn = None
        if not on:
            return
        from canvas_app.selflearn.tracker import OutcomeTracker
        from canvas_app.selflearn.words import WordLearner
        from canvas_app.speech.understanding import normalise_text, set_learned_misheard
        vocab = set(self._kw.cmd_words) | {w for p, _ in self._kw.cmd_phrases for w in p}
        for p in PARTS.values():
            for label in (p.name,) + tuple(getattr(p, "aliases", ()) or ()):
                vocab |= {w for w in normalise_text(label) if not w.isdigit()}
        cfg = self.engine.cfg
        high = {w for c in COMMANDS if cfg.tier(c.name)[0] == "high"
                for s in (c.name,) + tuple(c.synonyms) for w in normalise_text(s.replace("_", " "))}
        words = WordLearner(vocab, high, learned / "words.json", apply=set_learned_misheard)
        self.learn = OutcomeTracker(PROJECT_ROOT, GESTURE_TO_COMMAND, words, on_learned=self._on_learned)

    # ------------------------------------------------------------------ "here": the user's location, if allowed
    LOCATION_WAIT_S = 2.5            # enough when the browser already has permission; else Nova says how
    LOCATION_KEEP_S = 6 * 3600.0

    def _weather_here(self, web: Any) -> str:
        """The weather "here" with no city named: the browser's location after the user allows it (asked
        once per visit, through the browser's own prompt), else NOVA_CITY, else ask which city."""
        from canvas_app.assistant.free_cloud import user_env
        loc = self._location_now(self.LOCATION_WAIT_S)
        if loc is not None:
            return web.weather_at(loc[0], loc[1])
        city = user_env("NOVA_CITY")
        if city:
            return web.weather(city)
        if not self._location_denied:
            # the browser is showing its permission prompt: don't hold the answer (live, 17 Dec: 20 s of
            # silence, the user never saw the prompt). The weather follows on its own once allowed.
            self._weather_waiting = time.perf_counter()
            return ("Done: asked for the location. Tell the user in one sentence: to allow location in the "
                    "browser's prompt at the top left of the screen, or to tell you their city.")
        return ("Failed: the user did not share their location (or it is not available). Ask which city they "
                "are in; do not guess.")

    WEATHER_REFRESH_S = 540.0     # the weather cache lives 15 min: refreshed every 9, never stale when asked

    def weather_places(self) -> List[Tuple[str, Any, Any]]:
        """Where the user is likely to ask about: the browser's location, the city Nova remembers for them,
        NOVA_CITY. ("place", lat, lon) with either a name or coordinates."""
        from canvas_app.assistant import quick
        from canvas_app.assistant.free_cloud import user_env
        out: List[Tuple[str, Any, Any]] = []
        loc = self._location
        if loc is not None and time.perf_counter() - loc[2] <= self.LOCATION_KEEP_S:
            out.append(("", loc[0], loc[1]))
        try:
            city = quick.remembered_city(self.memory.facts(self.user.id, self.user.name))
        except Exception:  # noqa: BLE001
            city = ""
        for c in (city, user_env("NOVA_CITY")):
            if c and all(c.lower() != p.lower() for p, _, _ in out):
                out.append((c, None, None))
        return out

    def _weather_keeper(self) -> None:
        """Keeps the weather of the likely places fetched in the background (19 Dec: on a slow connection
        a weather answer waited 3 s for the place and 6 s for the forecast). Asking then reads the cache."""
        done: Dict[str, float] = {}
        while not self._stop.is_set():
            web = getattr(self, "web", None)
            if web is not None:
                for place, lat, lon in self.weather_places():
                    key = place.lower() or f"{lat:.2f},{lon:.2f}"
                    if time.monotonic() - done.get(key, -1e9) < self.WEATHER_REFRESH_S:
                        continue
                    try:
                        w, _ = (web.weather_data(place, fresh=True) if place
                                else web.weather_data(lat=lat, lon=lon, fresh=True))
                        if w is not None:
                            done[key] = time.monotonic()
                    except Exception:  # noqa: BLE001 - offline: try again next round
                        pass
            self._stop.wait(20.0)

    def set_location(self, lat: Any = None, lon: Any = None, denied: bool = False) -> None:
        """From the UI: the browser's location (the user allowed it), or a refusal. Kept for this visit only."""
        try:
            ok = not denied and -90 <= float(lat) <= 90 and -180 <= float(lon) <= 180
        except (TypeError, ValueError):
            ok = False
        if ok:
            self._location = (round(float(lat), 3), round(float(lon), 3), time.perf_counter())
        else:
            self._location_denied = True             # don't ask again this visit
        self._location_ready.set()
        asked, self._weather_waiting = self._weather_waiting, None
        if ok and asked is not None and time.perf_counter() - asked < 90.0 and not self.assistant.answering:
            self._ask("What's the weather here right now?", read_only=True)

    def _on_learned(self, kind: str, detail: Dict[str, Any]) -> None:
        self.emit("learned", kind=kind, **detail)

    # ------------------------------------------------------------------ the assistant as an agent
    def _tool(self, name: str, args: Dict[str, Any], request: str) -> str:
        """Run one of Nova's tools (called from the assistant's thread). State changes are handed to
        the decision loop, so they never race with voice, gestures or the UI."""
        from canvas_app.assistant.tools import part_info_text
        web = getattr(self, "web", None)
        if web is not None and name == "weather" and not str(args.get("place") or "").strip():
            return self._weather_here(web)
        if web is not None:
            out = web.run(name, args)
            if out is not None:
                return out
        if name == "remember":
            return self.memory.remember(self.user.id, str(args.get("text", "")), bool(args.get("shared")))
        if name == "forget_memory":
            from canvas_app.selflearn.memory import FORGET_RE
            if not FORGET_RE.search(request or ""):
                return "Failed: the user did not ask to forget anything; nothing was forgotten."
            return self.memory.forget(self.user.id, str(args.get("about", "")))
        if name == "verify_identity":
            if self.user.id == "guest":
                return ("Failed: nobody is signed in with Face ID. Tell the user: a technician signs in with Face ID "
                        "on the start screen first; guests can't sign off.")
            if self.user_live:
                return f"Done: already verified this session. Tell the user to say: Hey {self.opts.assistant_name}, sign off."
            if not self.opts.face_id:
                return "Failed: the face check is switched off on this computer."
            self.start_liveness()
            return ("Done: the face check started (prompts on screen). Tell the user in one sentence: look at the "
                    "camera, blink slowly, then turn your head to one side and back.")
        if name == "part_info":
            return part_info_text(self.resolve_part(str(args.get("part", ""))), PARTS, self.work.state())
        if name == "set_view":
            from canvas_app.assistant.tools import VIEWS
            view = str(args.get("view", ""))
            if view not in VIEWS:
                return f"Failed: unknown view {view}."
            fields, said = VIEWS[view]
            self.emit("view", **fields)
            return "Done: " + said
        if name == "set_reminder":
            return self.set_reminder(args.get("minutes"), args.get("text"), time.perf_counter())
        if name == "cancel_reminders":
            from canvas_app.assistant.tools import CANCEL_RE
            if not CANCEL_RE.search(request or ""):
                # live, 13 Dec: "remind me in an hour to ..." -> the model set it, then cancelled every
                # reminder, the new one too. Only the user's own words may cancel.
                return "Failed: the user did not ask to cancel reminders; nothing was cancelled."
            from canvas_app.assistant.tools import pick_reminders
            with self._rem_lock:
                if not self._reminders:
                    return "Done: there were no reminders."
                drop = set(pick_reminders(self._reminders, args.get("about")))
                gone = [r for i, r in enumerate(self._reminders) if i in drop]
                self._reminders = [r for i, r in enumerate(self._reminders) if i not in drop]
                left = len(self._reminders)
            if not gone:
                return "Failed: no reminder matches that; nothing was cancelled."
            names = ", ".join(w or "timer" for _, w, _ in gone)
            return f"Done: cancelled {len(gone)} ({names}); {left} still set."
        if name in ("do_action", "add_note", "do_step"):
            return self._on_loop({"action": "agent", "tool": name, "args": dict(args), "request": request})
        return f"Failed: no tool called {name}."

    # ------------------------------------------------------------------ reminders ("remind me in 10 minutes")
    REMINDER_LATE_S = 15.0           # wait up to this long for Nova / the TTS to finish before interrupting

    def set_reminder(self, minutes: Any, text: Any, now: float) -> str:
        from canvas_app.assistant.tools import REMINDER_MAX, REMINDER_MAX_MIN, due_text, duration_text, reminder_text
        try:
            minutes = float(minutes)
        except (TypeError, ValueError):
            return "Failed: minutes must be a number."
        if not (minutes > 0 and minutes <= REMINDER_MAX_MIN and math.isfinite(minutes)):
            return f"Failed: a reminder can be set from a few seconds up to {int(REMINDER_MAX_MIN // 60)} hours ahead."
        what = reminder_text(text)
        with self._rem_lock:
            due = now + minutes * 60.0
            if any(w == what and abs(d - due) < 60.0 for d, w, _ in self._reminders):
                return f"Done: that reminder is already set (in {duration_text(minutes)})."
            if len(self._reminders) >= REMINDER_MAX:
                return f"Failed: {REMINDER_MAX} reminders are already set."
            self._reminders.append((due, what, due_text(minutes, what)))
            self._reminders.sort()
        self.emit("reminder", state="set", text=what, minutes=round(minutes, 2))
        if not what:
            return f"Done: timer set for {duration_text(minutes)}."
        return f"Done: I'll remind you in {duration_text(minutes)}: {what}."

    def forget_visitor(self) -> None:
        """Between visitors (setup-screen reset): their reminders and the part "it" refers to."""
        with self._rem_lock:
            self._reminders = []
        self._last_part = (None, 0.0)
        self.memory.new_guest()                    # the next guest is someone else
        self._location, self._location_denied = None, False

    def reminders_text(self, now: float) -> str:
        from canvas_app.assistant.tools import duration_text
        with self._rem_lock:
            items = list(self._reminders)
        return "; ".join(f"in {duration_text(max(0.0, due - now) / 60.0)}: {what or 'timer'}" for due, what, _ in items)

    def _reminder_step(self, now: float) -> None:
        with self._rem_lock:
            if not self._reminders or now < self._reminders[0][0]:
                return
            talking = self.assistant.answering or self._tts_on
            if talking and now - self._reminders[0][0] < self.REMINDER_LATE_S:
                return                                 # let the current sentence finish first
            _, what, spoken = self._reminders.pop(0)
        part = self._part_in(what)
        offer = part is not None and self.pending is None and self.mode == "demo"
        cand = Candidate("inspect", part) if offer else None
        self._say(spoken + (" Shall I open it?" if offer else ""), topic="reminder", priority=1, suggestion=cand)
        self.emit("reminder", state="due", text=what)
        if cand is not None:                         # "yes" / thumbs up opens the part (normal rules apply)
            dec = Decision("confirm", "suggestion", None, None, [], {}, {}, 0, 0, 0, 0, now)
            self.pending = Pending("suggest", dec, [cand], now, now + self.opts.suggestion_timeout_s)
            self.emit("pending", state="open", **self.pending.as_dict())

    def resolve_part(self, raw: str) -> str:
        """A part id from the model: 'blade_9' as is; 'fan blade 9', 'Blade 9', 'blade-9' -> 'blade_9'.
        Unknown stays unchanged (the caller reports it)."""
        raw = (raw or "").strip()
        if not raw or raw in PARTS:
            return raw
        key = raw.lower().replace(" ", "_").replace("-", "_")
        if key in PARTS:
            return key
        return self._part_in(raw.replace("_", " ")) or raw

    def _part_in(self, text: str) -> Optional[str]:
        """The one part a sentence names ("re-check the torque on fan case bolt 4" -> bolt_4), else None."""
        from canvas_app.speech.understanding import KeywordParser, normalise_text
        try:
            found = KeywordParser.targets(normalise_text(text), self.targets()) or {}
        except Exception:  # noqa: BLE001 - only used for an offer
            return None
        return next(iter(found)) if len(found) == 1 else None

    def _on_loop(self, item: Dict[str, Any], timeout_s: float = 4.0) -> str:
        """Run a UI-style item on the decision loop and wait for its result text."""
        running = any(t.name == "decisions" and t.is_alive() for t in self._threads)
        if not running:                                  # tests / no loop: run here
            self._on_ui(item, time.perf_counter())
            return str(item.get("result", "Failed: no result."))
        done = threading.Event()
        item["done"] = done
        self._inputs.put(("ui", item))
        if not done.wait(timeout_s):
            return "Failed: the app did not respond in time."
        return str(item.get("result", "Failed: no result."))

    def _agent_step(self, fault: Optional[str], request: str, now: float) -> str:
        """The current procedure step of a fault, done with its own action (the agent's "fix it")."""
        fault = fault or self.work.active_fault
        f = self.work.fault(fault) if fault else None
        if f is None:
            return f"Failed: {fault} has no fault. Faults: " + ", ".join(x.part for x in self.work.faults) + "."
        step = self.work.current_step(f.part)
        if step is None:
            return f"Done: all steps for {PARTS[f.part].name} are already done."
        cmd, part = str(step["command"]), step.get("part")
        # same rules as any agent action: risky steps (remove, replace, tighten) still ask the user first
        res = self._agent_action(cmd, str(part) if part else None, request, now)
        if res.startswith("Waiting") and self.pending is not None:
            self.pending.followup = (f.part, request)          # after "yes": carry on with the job
        nxt = self.work.current_step(f.part)
        if res.startswith("Done:"):
            res += f" Next step: {nxt['text']}." if nxt else " All steps done."
        return res

    def _agent_action(self, cmd: str, part: Optional[str], request: str, now: float) -> str:
        """One action asked of the agent: the same rules as a spoken command."""
        from canvas_app.speech.understanding import fix_misheard, normalise_text
        spec = self.engine.commands.get(cmd)
        if spec is None:
            return f"Failed: unknown action {cmd}."
        part = self.resolve_part(part) if part else None
        if part is not None and part not in PARTS:
            return f"Failed: unknown part {part}."
        if not spec.needs_target:
            part = None
        elif part is None:
            part = self.lock.part or self._focus_state[0] or self._referent(now)
            if part is None:
                return "Failed: no part named and the user is not pointing at one. Ask which part."
        name = PARTS[part].name if part else ""
        if spec.operator_only and not self.operator_verified:
            self.emit("toast", level="warn", text="Only a verified technician can do that.")
            if self.user.can_sign_off and self.user.id != "guest" and self.liveness is None and self.opts.camera:
                self.start_liveness()
            return ("Refused: only the verified technician can do this. They must be signed in with Face ID "
                    "and pass the quick face check now on screen.")
        said = cmd in self._kw.all_commands(normalise_text(fix_misheard(request)))
        risky = spec.destructive or (self.engine.cfg.tier(cmd)[0] == "high" and not said)
        if risky:
            if self.pending is not None and self.pending.kind != "suggest":
                return "Failed: another question is already open on screen; the user must answer it first."
            dec = Decision("confirm", "asked by the assistant", None, None, [], {}, {}, 0, 0, 0, 0, now)
            self.pending = Pending("confirm", dec, [Candidate(cmd, part)], now, now + self.opts.pending_timeout_s)
            self.emit("pending", state="open", **self.pending.as_dict())
            what = f"{cmd.replace('_', ' ')} {name}".strip()
            return (f"Waiting: NOT done yet. '{what}' needs the user's OK first: the app is showing a Yes/No "
                    f"question.|SAY| To {what[0].lower() + what[1:]}, say yes or give a thumbs up.")
        ok, msg = self._execute(Candidate(cmd, part), "assistant")
        if ok and cmd == "mark":
            msg += " (Only flagged: any note text still needs add_note.)"
        return ("Done: " if ok else "Failed: ") + msg

    def speech_open(self, t_start: float, t_end: float = 0.0) -> bool:
        """Wake-word mode: may speech that started at t_start be acted on without "Hey Nova"?
        Yes while the assistant is awake (called, or its orb tapped, up to 8 s before the request
        starts) and while a question is open (yes / no / which one, Nova's offers)."""
        if not self.opts.wake_word or self.mode != "demo":
            # test mode (conflict trials) measures the fusion with plain commands ("mark target 4"):
            # a wake word there would drop every voice trial as "not called"
            return True
        return (self.pending is not None and self.answers_pending(t_start)) or t_start < self._wake_until

    ANSWER_LEAD_S = 0.5      # an answer may start at most this long before its question appeared

    def answers_pending(self, t_start: float) -> bool:
        """Can speech that started at t_start answer the open question? Not if it was said before the
        question existed (12 Dec: a "Thank you." that ended before a gesture's confirm sheet opened
        was taken as yes). 0 = unknown time (typed): yes."""
        p = self.pending
        return p is not None and (t_start <= 0.0 or t_start >= p.created - self.ANSWER_LEAD_S)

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

    def _mic_open(self) -> bool:
        now = time.perf_counter()
        return self.speech_open(now - 1.0) or self.answers_pending(now) or now < self._wake_until

    def _answer(self, question: str) -> str:
        """Answer without the language model (it is down, restarting or timed out): from the app's own
        data, so a question is never left hanging and the answer is still useful."""
        try:
            return offline_answer(question, self.work.state(), self.work.current_step(),
                                  self._part_in(question or ""), self.assistant.name)
        except Exception:  # noqa: BLE001 - the last resort must not fail
            return "One moment, my language model is restarting. You can still give commands, like inspect fan blade 7."

    GRAB_HINT_EVERY_S = 30.0

    def _grab_step(self, hands: Sequence[Any], t: float) -> None:
        """Two open hands hold the 3-D view (perception thread). Demo scene, system on, nothing else
        using the hands (calibration, Face ID set-up)."""
        free = self.mode == "demo" and self.toggle.on and self.calib is None and self.enroll is None
        if not free:
            if self.grab.state.active:
                self.grab.reset()
                self.emit("grab", on=False, reason="paused")
            return
        for ev in self.grab.update(hands, t, self._aspect):
            if ev["kind"] == "move":
                self.emit("view_move", zoom=ev["zoom"], rotate=ev["rotate"], tilt=ev["tilt"])
            elif ev["kind"] == "start":
                self.proactive.note_activity(t)
                self.emit("grab", on=True)
                self._inputs.put(("grab_start", t))        # drop a gesture the raising hands just fired
                if t - self._grab_hint_t > self.GRAB_HINT_EVERY_S:
                    self._grab_hint_t = t
                    self.emit("toast", level="info",
                              text="Holding the engine: pull apart to zoom in, move to turn. Drop a hand to let go.")
            else:
                self.emit("grab", on=False, **{k: v for k, v in ev.items() if k != "kind"})

    GRAB_DROP_S = 1.5        # a gesture this long before a grab started was the hands coming up

    def _on_grab_start(self, t: float) -> None:
        """Two hands just grabbed the view: a gesture-only episode from the last moment was the hands
        being raised (18 Dec: raising them read as swipe left and ran undo), so it is dropped."""
        ep = self.episode
        if ep is not None and ep.speech is None and ep.gesture is not None and t - ep.gesture.t <= self.GRAB_DROP_S:
            self.episode = None
            self.emit("gesture", label=ep.gesture.label, conf=round(ep.gesture.conf, 3), hand=ep.gesture.hand,
                      source=ep.gesture.source, ignored="moving view", command=None)

    def _on_gesture(self, g: GestureInput, now: float) -> None:
        arming = self.grab.state.arming > 0.0
        if (self.grab.blocking(g.t) or arming) and g.label not in ("thumbs_up", "thumbs_down"):
            # the hands are moving the 3-D view: a swipe or wave read from that is not a command
            self.emit("gesture", label=g.label, conf=round(g.conf, 3), hand=g.hand, source=g.source,
                      ignored="moving view", command=None)
            return
        cooling = (g.label not in ("wave", "thumbs_up", "thumbs_down")
                   and now - self._last_gesture_t < GESTURE_COOLDOWN_S)
        # a wave only switches the system on: while it is on, a wave means nothing, and the heuristic
        # wave detector fires on ordinary hand movement (12 Dec log: ~60 times in 6 min, its "Wave" tag
        # covering the loop the user was making)
        idle_wave = g.label == "wave" and self.toggle.on
        self.emit("gesture", label=g.label, conf=round(g.conf, 3), hand=g.hand, source=g.source,
                  ignored="cooldown" if cooling else ("already on" if idle_wave else None),
                  command="tap" if g.label == TAP_GESTURE else GESTURE_TO_COMMAND.get(g.label))
        if cooling:
            return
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
        if g.label == TAP_GESTURE:
            self._on_tap(g, now)
            return
        if g.label not in GESTURE_TO_COMMAND:
            return
        self._last_gesture_t = now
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

    def _on_tap(self, g: GestureInput, now: float) -> None:
        """Pinch = tap. Where the cursor was when the pinch STARTED picks the part (the drag that
        follows doesn't matter); with nothing under it, the locked part. The UI turns the `tap` event
        into a press of the action chip / Yes-No button under the cursor, or a selection of the part.
        A direct touch, like a mouse click: not scored by the equation, works while paused."""
        if self.mode != "demo":
            return
        self._last_gesture_t = now
        t0 = g.times[0] if g.times else g.t
        smp = self._sample_at(t0) or (self.history[-1] if self.history else None)
        pt = smp.pointer if smp is not None else None
        part = part_under(pt, self.targets()) or self.lock.part
        if part is not None and self.lock.set(part, now):
            self.emit("lock", part=part, name=PARTS[part].name if part in PARTS else part)
        self.emit("tap", hand=g.hand, x=None if pt is None else round(pt[0], 4),
                  y=None if pt is None else round(pt[1], 4), part=part,
                  name=PARTS[part].name if part in PARTS else None)

    def _on_ui(self, item: Dict[str, Any], now: float) -> None:
        self.proactive.note_activity(now)
        a = item.get("action")
        if a == "agent":
            try:
                args = item.get("args") or {}
                if item.get("tool") == "do_step":
                    item["result"] = self._agent_step(str(args.get("fault") or "") or None,
                                                      str(item.get("request", "")), now)
                elif item.get("tool") == "add_note":
                    part = self.resolve_part(str(args.get("part") or "")) or None
                    text = str(args.get("text") or "").strip()
                    if not text:
                        item["result"] = "Failed: empty note."
                    elif part is not None and part not in PARTS:
                        item["result"] = f"Failed: unknown part {part}."
                    else:
                        self.work.add_note(part, text, self.user.name)
                        self.save_job()
                        self.emit("workorder", **self.work.state())
                        item["result"] = "Done: note added to the report."
                else:
                    cmd = str(args.get("command", ""))
                    req = str(item.get("request", ""))
                    if cmd in ("next_step", "previous_step") and self._agent_skips.get(req, 0) >= 1:
                        # the model once "fixed" a fault by pressing next step five times (12 Dec)
                        item["result"] = "Failed: only one step change per request. Use do_step to do a step."
                    else:
                        if cmd in ("next_step", "previous_step"):
                            self._agent_skips = {req: self._agent_skips.get(req, 0) + 1}
                        item["result"] = self._agent_action(cmd, str(args.get("part") or "") or None, req, now)
            except Exception as exc:  # noqa: BLE001 - the agent gets a result, the loop goes on
                log.exception("agent action failed")
                item["result"] = f"Failed: {exc}"
            finally:
                if item.get("done") is not None:
                    item["done"].set()
            return
        if a == "command":
            cmd, tgt = item.get("command"), item.get("target")
            spec = self.engine.commands.get(cmd)
            if spec is None:
                return
            if spec.operator_only and not self.operator_verified:
                self.emit("toast", level="warn", text="Only a verified technician can do that.")
                return
            self._execute(Candidate(cmd, tgt), str(item.get("how") or "ui"))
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
        ok, _ = self._execute(cand, how)
        if ok and p.followup is not None:
            self._continue_job(*p.followup)

    JOB_MAX_STEPS = 6

    def _continue_job(self, fault: str, request: str) -> None:
        """The user said yes to a step of a job the assistant was asked to do ("fix the EGT probe"):
        go on with the next steps, stopping at the next one that needs their OK (Jarvis-style).
        Deterministic: no language-model call, so it is fast and says only what really happened."""
        said: List[str] = []
        now = time.perf_counter()
        for _ in range(self.JOB_MAX_STEPS):
            if self.work.current_step(fault) is None:
                said.append(f"That's every step for {PARTS[fault].name}.")
                break
            res = self._agent_step(fault, request, now)
            if res.startswith("Done:"):
                body = res[5:].strip()
                said.append(body.split(". ")[0].rstrip(".") + ".")
                if "All steps done" in body or "already done" in body:
                    break
                continue
            if res.startswith("Waiting"):
                said.append(res.split("|SAY|", 1)[1].strip() if "|SAY|" in res else "I need your OK for the next step.")
            elif res.startswith("Refused"):
                said.append("The last step is the sign-off: the verified technician has to do it, "
                            "after the face check on screen.")
            break
        if said:
            self._say(" ".join(said), topic="agent")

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

    @staticmethod
    def question_text(p: "Pending") -> Optional[str]:
        """The open question, said aloud in a few words (the sheet shows the details and the buttons).
        Short on purpose: speech overlapping the app's own voice is dropped as echo, so a long prompt would
        swallow a quick "yes"."""
        def thing(c: Candidate) -> str:
            return PARTS[c.target].name if c.target in PARTS else c.command.replace("_", " ")

        def act(c: Candidate) -> str:
            verb = c.command.replace("_", " ")
            return f"{verb} {PARTS[c.target].name}" if c.target in PARTS else verb
        if p.kind == "confirm" and p.options:
            a = act(p.options[0])
            return a[0].upper() + a[1:] + "?"
        if p.kind == "ask_target":
            return f"Which part to {p.command.replace('_', ' ')}?" if p.command else "Which part?"
        if p.kind == "clarify" and len(p.options) >= 2:
            a, b = p.options[0], p.options[1]
            if a.command == b.command:
                return f"{thing(a)} or {thing(b)}?"
            x, y = act(a), act(b)
            return f"{x[0].upper() + x[1:]}, or {y}?"
        return None

    def _ask_aloud(self, p: Optional["Pending"]) -> None:
        text = self.question_text(p) if p is not None else None
        if text:
            self._say(text, topic="question")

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
            self._ask_aloud(self.pending)
            return
        self._execute(cand, how)

    # ------------------------------------------------------------------ scoring
    def lip_activity(self, t0: float, t1: float) -> Optional[float]:
        """How much the mouth of the face in view moved while [t0, t1] was being said (p90 - p10 of
        mouth_openness), or None when that can't be judged (no camera, face not in view most of the
        time). The speech service drops speech said while the visible person's lips stayed still."""
        samples = [s for s in list(self.history) if t0 - 0.1 <= s.t <= t1 + 0.1]
        if len(samples) < 5:
            return None
        vals = [s.mouth for s in samples if s.face and s.mouth is not None]
        if len(vals) < 5 or len(vals) < 0.6 * len(samples):
            return None
        return float(np.percentile(vals, 90) - np.percentile(vals, 10))

    FACING_YAW, FACING_PITCH = 35.0, 30.0       # same limits as the intent gate's "facing the screen"

    def facing_screen(self, t0: float, t1: float) -> bool:
        """Did the person in front face the screen for most (>= 60%) of [t0, t1]? (look to talk)"""
        samples = [s for s in list(self.history) if t0 - 0.1 <= s.t <= t1 + 0.1]
        if len(samples) < 5:
            return False
        facing = [s for s in samples if s.face and s.yaw is not None and s.pitch is not None
                  and abs(s.yaw) <= self.FACING_YAW and abs(s.pitch) <= self.FACING_PITCH]
        return len(facing) >= 0.6 * len(samples)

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
            # the start of the gesture, not when it fired: drawing a loop or a swipe moves the cursor
            # off the part the user meant (12 Dec: loops inspected the neighbouring part)
            t_ref, ref_src = (g.times[0], "gesture start") if g.times else (g.t, "gesture")
        elif s is not None and s.words:
            t_ref, ref_src = s.words[0].start, "speech start"
        else:
            t_ref, ref_src = ep.opened, "episode"
        smp = self._sample_at(t_ref)

        def nearest(lo: float, hi: float) -> float:
            """The point of an input's time span closest to t_ref (an utterance or a gesture lasts a while)."""
            return min(max(t_ref, lo), hi)

        evidence: Dict[str, ModalityEvidence] = {}
        if s is not None:
            cmd = s.command_probs
            tgt = None if s.target_mode == "pointed" else s.target_probs
            asr = s.asr_conf
            if getattr(s, "keyword_backed", False) and s.understanding_conf >= 0.9:
                asr = max(asr, AGREED_ASR_FLOOR)
            q = speech_quality(self.speech.snr_db if self.speech else None, asr, s.understanding_conf)
            evidence["voice"] = voice_evidence(cmd, tgt, q, {"text": s.text, "source": s.source})
            # typed text has no word times: no time weighting for it
            evidence["voice"].t = nearest(s.words[0].start, s.words[-1].end) if s.words else None
        use_pointer = smp is not None and smp.pointer is not None and (g is not None or smp.pointing)
        if g is not None or use_pointer:
            evidence["gesture"] = gesture_evidence(
                g.label if g else None, g.conf if g else 0.0, GESTURE_TO_COMMAND,
                smp.pointer if use_pointer else None, self.opts.pointer_sigma, 1.0, targets)
            if g is not None:
                evidence["gesture"].t = nearest(g.times[0], g.t) if g.times else g.t
            else:
                evidence["gesture"].t = smp.t                      # pointing only: read at t_ref
        lock_id = self._lock_target(s, smp, targets, at=t_ref if g is not None else None)
        if g is not None and lock_id is not None and self.lock.part != lock_id and self.mode == "demo":
            # the gesture's own motion moved or released the lock: put it back
            self.lock.set(lock_id, now)
            self.emit("lock", part=lock_id, name=PARTS[lock_id].name if lock_id in PARTS else lock_id)
        if lock_id is not None:
            # the part the user pointed at and held: the gesture (or "this") means it, even though the
            # fingertip moved while forming the gesture
            ev = evidence.get("gesture")
            if ev is None:
                ev = evidence["gesture"] = ModalityEvidence("gesture", None, None, 1.0, True,
                                                            {"gesture": None, "conf": 0.0, "pointer": None})
                ev.t = t_ref
            ev.target_probs = {lock_id: 1.0}
            ev.detail["locked"] = lock_id
        elif self.mode == "demo" and "gesture" in evidence and evidence["gesture"].target_probs:
            lit = self._hover_of(smp, targets)
            if lit is not None and self._lit_wins(lit, evidence["gesture"].target_probs, targets):
                evidence["gesture"].target_probs = {lit: 1.0}
                evidence["gesture"].detail["hover"] = lit
        referent = None
        spoken = self.engine.commands.get(max(s.command_probs, key=s.command_probs.get)) \
            if (s is not None and s.command_probs) else None
        if (lock_id is None and spoken is not None and spoken.needs_target and not s.target_probs
                and self.mode == "demo" and not (evidence.get("gesture") and evidence["gesture"].target_probs)):
            referent = self._referent(now)
            if referent is not None:
                # "now replace it" right after "remove EGT probe 2": nothing pointed at, so "it" is the
                # part just worked on (12 Dec log: the app asked "which part?")
                evidence["voice"].target_probs = {referent: 1.0}
                evidence["voice"].detail["referent"] = referent
        if smp is not None and smp.gaze is not None and self.gaze_model is not None and self.gaze_trusted():
            evidence["gaze"] = gaze_evidence(smp.gaze, (self.gaze_model.sigma_x, self.gaze_model.sigma_y),
                                             targets, 1.0 if smp.face else 0.0)
            evidence["gaze"].t = smp.t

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
        from canvas_app.fusion.engine import DEMO_CONFLICT_ASK_TIERS
        # demo: a clear voice-vs-pointing conflict on a safe command is settled by the equation; the test
        # canvas keeps asking on every conflict (the trials measure exactly that)
        self.engine.cfg.conflict_ask_tiers = (DEMO_CONFLICT_ASK_TIERS if self.mode == "demo"
                                              else ("safe", "high", "default"))
        dec = self.engine.decide(evidence, targets, self.toggle.value, intent.value,
                                 self.operator_verified, now, t_ref=t_ref)
        if (dec.kind == "execute" and dec.best and s is not None and s.command_probs
                and not getattr(s, "keyword_backed", True)
                and self.engine.cfg.tier(dec.best.candidate.command)[0] == "high"
                and not (g is not None and GESTURE_TO_COMMAND.get(g.label) == dec.best.candidate.command)):
            # only the language model heard this order (no command word in the words): ask first
            dec.kind, dec.reason = "confirm", "only the language model heard a command: confirm"
        if (dec.kind == "execute" and dec.best and s is not None and getattr(s, "rescued", False)
                and self.engine.cfg.tier(dec.best.candidate.command)[0] == "high"
                and not (g is not None and GESTURE_TO_COMMAND.get(g.label) == dec.best.candidate.command)):
            # heard through room noise (Whisper unsure of its own words): a risky step is asked first
            dec.kind, dec.reason = "confirm", "heard through noise: confirm"

        info = {"ref": ref_src, "t_ref": t_ref, "speech": s.text if s else None,
                "gesture": {"label": g.label, "conf": round(g.conf, 3), "source": g.source} if g else None,
                "pointer": list(smp.pointer) if use_pointer and smp else None,
                "locked": lock_id,
                "referent": referent,
                "gaze": list(smp.gaze) if smp and smp.gaze else None,
                "intent": {"value": intent.value, "prob": round(intent.prob, 3), "reason": intent.reason,
                           "features": {k: round(float(v), 4) for k, v in feats.items()}},
                "evidence": {k: {"quality": round(v.quality, 3), "cmd": v.command_probs,
                                 "tgt": _top(v.target_probs),
                                 "dt": None if v.t is None else round(v.t - t_ref, 3)} for k, v in evidence.items()},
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
        if self.learn is not None and self.mode == "demo":
            try:
                self.learn.on_decision(payload, info, g, self.user.id, now)
            except Exception:  # noqa: BLE001 - learning must never break the demo
                log.exception("self-learning (decision) failed")
        if self.mode != "demo":
            return dec

        # the user is struggling (asked again, not heard): the assistant may give a tip (proactive COACH)
        if dec.kind == "clarify":
            self.proactive.note_struggle("which_part" if dec.extra.get("ask") == "target" else "close_parts", now)
        elif dec.kind == "ignore" and dec.reason == "signal too weak":
            self.proactive.note_struggle("not_heard" if s is not None else "gesture_unsure", now)

        if dec.kind == "execute" and dec.best:
            self._execute(dec.best.candidate, "fusion")
        elif dec.kind == "confirm" and dec.best:
            self.pending = Pending("confirm", dec, [dec.best.candidate], now, now + self.opts.pending_timeout_s)
            self.emit("pending", state="open", **self.pending.as_dict())
            self._ask_aloud(self.pending)
        elif dec.kind == "clarify":
            if dec.extra.get("ask") == "target":
                self.pending = Pending("ask_target", dec, [], now, now + self.opts.pending_timeout_s,
                                       command=str(dec.extra.get("command")))
            else:
                opts = [c.candidate for c in dec.ranked[:2]]
                self.pending = Pending("clarify", dec, opts, now, now + self.opts.pending_timeout_s)
            self.emit("pending", state="open", **self.pending.as_dict())
            self._ask_aloud(self.pending)
        elif dec.kind == "ignore" and dec.reason == "system is off":
            if now - self._paused_hint_t >= PAUSED_HINT_EVERY_S:   # never silently ignore the user
                self._paused_hint_t = now
                self.emit("toast", level="info",
                          text=f"I'm paused. Wave or say \"Hey {self.opts.assistant_name}\" to start.")
        elif dec.kind == "ignore" and dec.reason == "signal too weak":
            # heard something like a command, but too faint / unsure / out of step to act on
            if s is not None:
                # ask aloud, and listen for the repeat without the name (in wake-word mode it would be
                # dropped as "not called" otherwise)
                self._wake_until = max(self._wake_until, now + self.WAKE_WINDOW_S)
                self._say("Sorry, say that again?", topic="question")
            else:
                self.emit("toast", level="info", text="Not sure about that gesture. Try it once more?")
        elif dec.kind == "ignore" and dec.reason == "operator verification required" and s is None:
            # a gesture alone (a fist = reset): strangers' relaxed hands read as a fist (16 Dec stranger
            # test: ~15% of natural movement at IPN people's webcams), so a warning or a face check here
            # would pop up for something nobody asked for. Logged with the decision, nothing shown.
            pass
        elif dec.kind == "ignore" and dec.reason == "operator verification required":
            what = dec.best.candidate.command if dec.best else "complete"
            act = {"complete": "Sign-off", "reset": "Resetting the job"}.get(what, "That")
            msg = (f"{act} needs a verified technician. "
                   + ("Complete the face check." if self.user.can_sign_off else "Guests can't do that."))
            self.emit("toast", level="warn", text=msg)
            if self.user.can_sign_off and self.user.id != "guest" and self.liveness is None and self.opts.camera:
                self.start_liveness()
        return dec

    REFERENT_S = 60.0       # "it" / a bare "replace" may mean the part acted on this recently

    def _referent(self, now: float) -> Optional[str]:
        """The part the last action was on, if recent and still a part on screen."""
        part, t = self._last_part
        if part is None or now - t > self.REFERENT_S or part not in PARTS:
            return None
        return part

    def _load_job(self) -> bool:
        path = self.opts.job_file
        if path is None or not Path(path).is_file():
            return False
        try:
            ok = self.work.from_json(json.loads(Path(path).read_text(encoding="utf-8")))
        except Exception:  # noqa: BLE001 - unreadable: start a fresh job
            ok = False
        log.info("work order %s", f"resumed from {path}" if ok else "started fresh (saved job not usable)")
        return ok

    def save_job(self) -> None:
        """Write the job to disk (atomic: a crash mid-write never leaves a broken file)."""
        path = self.opts.job_file
        if path is None:
            return
        try:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.work.to_json()), encoding="utf-8")
            tmp.replace(path)
        except Exception:  # noqa: BLE001 - saving is a convenience; the live job goes on
            log.exception("saving the work order failed")

    def _execute(self, cand: Candidate, how: str) -> Tuple[bool, str]:
        ok, msg = self.work.execute(cand.command, cand.target, self.user.name)
        if ok:
            self.save_job()
        if ok and cand.target:
            self._last_part = (cand.target, time.perf_counter())
        elif ok and cand.command == "reset":
            self._last_part = (None, 0.0)
        self.proactive.note_activity(time.perf_counter())
        if ok and cand.command == "reset":
            self.proactive.reset()
            if self.lock.clear():
                self.emit("lock", part=None, name=None)
        self.emit("action", ok=ok, command=cand.command, target=cand.target,
                  target_name=PARTS[cand.target].name if cand.target in PARTS else None,
                  message=msg, how=how, user=self.user.name)
        self.emit("workorder", **self.work.state())
        return ok, msg

    # ------------------------------------------------------------------ snapshot for the UI
    def _lock_view(self) -> Dict[str, Any]:
        cand, prog = self.lock.progress(time.perf_counter())
        smp = self.history[-1] if self.history else None
        pointing = smp is not None and smp.pointing and time.perf_counter() - smp.t < 0.5
        # hover: the part under the pointing finger (sticky, perception/lock.py); the UI highlights it
        return {"part": self.lock.part, "dwell": cand, "progress": round(prog, 3),
                "hover": self.lock.hover.part if pointing else None}

    def snapshot(self) -> Dict[str, Any]:
        c = self.calib
        calib = None
        if c is not None:
            calib = {"phase": c["phase"], "elapsed": round(time.perf_counter() - c["t0"], 3),
                     "duration": c["duration"]}
        return {
            "t": time.time(), "fps": round(self.fps, 1), "mode": self.mode,
            "hands": self.hands_view, "face": self.face_view,
            "gaze": None if self.gaze_point is None or not self.gaze_trusted()
            else [round(self.gaze_point[0], 4), round(self.gaze_point[1], 4)],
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
            "grab": {"active": self.grab.state.active, "arming": round(self.grab.state.arming, 2)},
            "recording": None if not self.recorder.recording else {
                "label": self.recorder.take.label, "hand": self.recorder.take.hand,
                "elapsed": round(time.perf_counter() - self.recorder.take.started, 2),
                "duration": self.recorder.take.duration},
            # wake-word mode: the UI shows listening / thinking only for speech that will be acted on
            "speech": {"listening": bool(self.speech and self.speech.listening and self._mic_open()),
                       "processing": bool(self.speech and getattr(self.speech, "processing", False)
                                          and self._mic_open()),
                       "awake": time.perf_counter() < self._wake_until,
                       "wake_word": self.opts.wake_word,
                       "snr_db": None if not self.speech or self.speech.snr_db is None else round(self.speech.snr_db, 1),
                       # live mic level 0..1 (-60 dBFS .. -10 dBFS): drives the voice animation
                       "level": round(min(1.0, max(0.0, (getattr(getattr(self.speech, "hub", None), "level_db",
                                                                 -120.0) + 60.0) / 50.0)), 3),
                       "ready": self.speech is not None},
            "episode": None if self.episode is None else {
                "speech": self.episode.speech.text if self.episode.speech else None,
                "gesture": self.episode.gesture.label if self.episode.gesture else None},
            "pending": None if self.pending is None else self.pending.as_dict(),
            "lock": self._lock_view(),
            "assistant": {"name": self.opts.assistant_name, "answering": self.assistant.answering,
                          "proactive": self.opts.proactive and not self.proactive.muted},
        }


def _top(d: Optional[Dict[str, float]], k: int = 3) -> Optional[Dict[str, float]]:
    if not d:
        return None
    return {key: round(v, 3) for key, v in sorted(d.items(), key=lambda kv: kv[1], reverse=True)[:k]}


def offline_answer(question: str, state: Dict[str, Any], step: Optional[Dict[str, Any]],
                   part: Optional[str], name: str = "Nova") -> str:
    """Nova's answer from local data only (no language model): help, a part's card, the time, or the
    job status. Short, spoken, never "I don't know"."""
    from canvas_app.assistant.chat import is_help_request
    from canvas_app.assistant.tools import part_info_text
    q = (question or "").lower()
    open_faults = [f for f in state.get("faults", []) if not f.get("done")]
    nxt = ((f"The next step is: {step['text']}" + (f", spec {step['spec']}." if step.get("spec") else "."))
           if step else "All repair steps are complete.")
    if is_help_request(question or ""):
        return (f'Look at the screen and say what to do, for example "inspect fan blade 7", or start with "Hey {name}". '
                f"Or point at a part and hold still until it locks. {nxt}")
    if part:
        info = part_info_text(part, PARTS, state)
        if not info.startswith("Failed"):
            return " ".join(_SENT_SPLIT.split(info)[:2])
    if re.search(r"\b(time|date|day)\b", q) and re.search(r"\b(what|which|tell)\b", q):
        return time.strftime("It's %H:%M on %A, %d %B %Y.").replace(" 0", " ")
    faults = (f"{len(open_faults)} fault{'s' if len(open_faults) != 1 else ''} still open. " if open_faults
              else "No faults open. ")
    return f"I'm working offline for a moment, so I'll keep it short. {faults}{nxt}"


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
