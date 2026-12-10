"""Speech service: microphone -> utterances -> Whisper (+ Vosk in parallel) -> understanding.

Runs entirely in background threads. The runtime polls `results` for SpeechInterpretation
objects and reads `listening`, `snr_db` and `status` for the UI.
Every part degrades gracefully: no Whisper -> Vosk text; no LLM -> keyword parser;
no microphone -> speech reported as offline, the rest of the system keeps working.
"""
from __future__ import annotations

import concurrent.futures as cf
import queue
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from canvas_app.fusion.types import CommandSpec, Target
from canvas_app.speech.asr import Transcript, WhisperASR, hallucination_reason
from canvas_app.speech.audio import AudioHub, NoiseMeter, Utterance, UtteranceSegmenter, normalise_level
from canvas_app.speech.grammar import GrammarRecognizer
from canvas_app.speech.llm import LocalLLM
from canvas_app.speech.understanding import SpeechInterpretation, SpeechUnderstanding


class SpeechService:
    def __init__(self, commands: Sequence[CommandSpec], vocabulary: List[str],
                 targets_fn: Callable[[], Sequence[Target]], context_fn: Callable[[], str],
                 pending_fn: Callable[[], bool], use_whisper: bool = True, use_llm: bool = True,
                 whisper_model: str = "large-v3-turbo", device: Optional[int] = None,
                 wake_name: str = "nova") -> None:
        self.status: Dict[str, str] = {}
        self.targets_fn, self.context_fn, self.pending_fn = targets_fn, context_fn, pending_fn
        self.results: "queue.Queue[SpeechInterpretation]" = queue.Queue()
        self.transcripts: "queue.Queue[Dict[str, object]]" = queue.Queue()
        # live words while speaking + the wake word ({"kind": "partial" | "wake", "text", "t"})
        self.live_events: "queue.Queue[Dict[str, object]]" = queue.Queue(maxsize=200)
        self.live = None
        self.wake_name = wake_name
        self._busy = 0                    # utterances heard but not yet understood
        self._busy_lock = threading.Lock()
        self.meter = NoiseMeter()
        self.hub = AudioHub(device)
        self.segmenter = UtteranceSegmenter(self._on_utterance, self.meter)
        self.hub.subscribe(self.segmenter.push)
        self._pool = cf.ThreadPoolExecutor(max_workers=3, thread_name_prefix="speech")
        self._work: "queue.Queue[Optional[Utterance]]" = queue.Queue()
        self.vocabulary = vocabulary
        self.asr: Optional[WhisperASR] = None
        self.grammar: Optional[GrammarRecognizer] = None
        self.llm: Optional[LocalLLM] = None
        self._use_whisper, self._use_llm, self._whisper_model = use_whisper, use_llm, whisper_model
        self.understanding = SpeechUnderstanding(commands, None)
        self.understanding.call_name = wake_name.lower()
        self.use_llm_for_commands = use_llm
        self._thread: Optional[threading.Thread] = None
        # the app's own voice (front-end text-to-speech): utterances overlapping it are ignored
        self._tts_lock = threading.Lock()
        self._tts_on_since: Optional[float] = None
        self._tts_spans: List[Tuple[float, float]] = []
        self.dropped_own_voice = 0

    # ------------------------------------------------------------------ setup
    def load(self, progress: Callable[[str, str], None] = lambda k, v: None) -> None:
        """Load models (slow): call once at startup, reports progress for the pre-flight screen."""
        try:
            self.grammar = GrammarRecognizer(self.vocabulary)
            self.status["vosk"] = f"ok ({self.grammar.model_path.name})"
        except Exception as exc:  # noqa: BLE001
            self.status["vosk"] = f"unavailable: {exc}"
        progress("vosk", self.status["vosk"])
        try:
            from canvas_app.speech.live import LiveTranscriber
            self.live = LiveTranscriber(self._live_partial, self._live_wake, name=self.wake_name)
            self.live.muted = lambda t: self.is_own_voice(t, t)
            self.status["live_captions"] = f"ok ({self.live.model_path.name})"
        except Exception as exc:  # noqa: BLE001 - captions and wake word are optional
            self.live = None
            self.status["live_captions"] = f"unavailable: {exc}"
        progress("live_captions", self.status["live_captions"])
        if self._use_whisper:
            try:
                self.asr = WhisperASR(self._whisper_model)
                self.asr.set_vocabulary(self.vocabulary)
                self.asr.warmup()
                self.status["whisper"] = f"ok ({self.asr.model_name} on {self.asr.device})"
            except Exception as exc:  # noqa: BLE001
                self.asr = None
                self.status["whisper"] = f"unavailable: {exc}"
            progress("whisper", self.status["whisper"])
        if self._use_llm:
            try:
                self.llm = LocalLLM()
                if self.llm.ready:
                    w = self.llm.warmup()
                    if w.ok:
                        self._attach_llm(w.latency_ms)
                    else:
                        # A cold model load can take minutes (first load, GPU busy, laptop on
                        # battery). Keep the keyword parser meanwhile and retry in the background.
                        self.status["llm"] = f"loading in background ({self.llm.model}: {w.error})"
                        threading.Thread(target=self._llm_retry, args=(progress,), name="llm-warmup",
                                         daemon=True).start()
                else:
                    self.status["llm"] = "unavailable: no Ollama model installed"
            except Exception as exc:  # noqa: BLE001
                self.status["llm"] = f"unavailable: {exc}"
            progress("llm", self.status["llm"])

    def _attach_llm(self, warmup_ms: float) -> None:
        self.understanding.llm = self.llm
        self.status["llm"] = f"ok ({self.llm.model}, warm-up {warmup_ms:.0f} ms)"

    def _llm_retry(self, progress: Callable[[str, str], None], interval_s: float = 10.0,
                   attempts: int = 30) -> None:
        """Retry the LLM warm-up until it answers, then switch it on for the rest of the session."""
        for _ in range(attempts):
            time.sleep(interval_s)
            w = self.llm.warmup()
            if w.ok:
                self._attach_llm(w.latency_ms)
                progress("llm", self.status["llm"])
                return
        self.status["llm"] = f"unavailable: no answer from {self.llm.model} after retries"
        progress("llm", self.status["llm"])

    def _live_event(self, ev: Dict[str, object]) -> None:
        try:
            self.live_events.put_nowait(ev)
        except queue.Full:
            pass

    def _live_partial(self, text: str, t: float) -> None:
        self._live_event({"kind": "partial", "text": text, "t": t})

    def _live_wake(self, text: str, t: float) -> None:
        self._live_event({"kind": "wake", "text": text, "t": t})

    def start(self) -> None:
        if self.live is not None:
            live = self.live
            self.hub.subscribe(lambda block, t: live.push(block, t, self.segmenter.in_speech))
        self._thread = threading.Thread(target=self._loop, name="SpeechWorker", daemon=True)
        self._thread.start()
        try:
            self.hub.start()
            self.status["microphone"] = f"ok ({self.hub.device_name})"
        except Exception as exc:  # noqa: BLE001
            self.status["microphone"] = f"unavailable: {exc}"

    def close(self) -> None:
        self._work.put(None)
        if self.live is not None:
            self.live.close()
        self.hub.close()
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------ live state
    @property
    def listening(self) -> bool:
        return self.segmenter.in_speech

    @property
    def processing(self) -> bool:
        """An utterance has ended and is being transcribed / understood right now."""
        return self._busy > 0

    @property
    def snr_db(self) -> Optional[float]:
        return self.meter.snr_db

    @property
    def noise_floor_db(self) -> float:
        return self.meter.floor_db

    # ------------------------------------------------------------------ the app's own voice
    TTS_ECHO_S = 0.6          # room echo / speaker tail after the UI stops speaking
    TTS_MAX_S = 20.0          # a missing "stopped speaking" message can't mute the mic for long

    def set_speaking(self, on: bool, now: Optional[float] = None) -> None:
        """The UI is (not) speaking through the laptop speakers right now."""
        now = time.perf_counter() if now is None else now
        with self._tts_lock:
            if on and self._tts_on_since is None:
                self._tts_on_since = now
            elif not on and self._tts_on_since is not None:
                self._tts_spans = (self._tts_spans + [(self._tts_on_since, now)])[-20:]
                self._tts_on_since = None

    def is_own_voice(self, t_start: float, t_end: float) -> bool:
        """Did this utterance overlap the app speaking (plus echo)?"""
        with self._tts_lock:
            since = self._tts_on_since
            if since is not None and t_end - since > self.TTS_MAX_S:   # UI never said it stopped
                self._tts_spans = (self._tts_spans + [(since, since + self.TTS_MAX_S)])[-20:]
                self._tts_on_since = since = None
            spans = list(self._tts_spans) + ([(since, max(t_end, since))] if since is not None else [])
        return any(t_start < e + self.TTS_ECHO_S and t_end > s for s, e in spans)

    # ------------------------------------------------------------------ pipeline
    def _on_utterance(self, utt: Utterance) -> None:
        if self.is_own_voice(utt.t_start, utt.t_end):
            self.dropped_own_voice += 1
            self.status["own_voice_dropped"] = str(self.dropped_own_voice)
            return
        with self._busy_lock:
            self._busy += 1
        self._work.put(utt)

    def process(self, utt: Utterance) -> SpeechInterpretation:
        """Transcribe one utterance (Whisper and Vosk in parallel) and interpret it."""
        audio = normalise_level(utt.audio)
        f_w = self._pool.submit(self.asr.transcribe, audio, utt.t_start) if self.asr else None
        f_v = self._pool.submit(self.grammar.recognise, audio, utt.t_start) if self.grammar else None
        tr_w: Optional[Transcript] = None
        tr_v: Optional[Transcript] = None
        try:
            tr_w = f_w.result(timeout=6.0) if f_w else None
        except Exception as exc:  # noqa: BLE001
            self.status["whisper_last_error"] = repr(exc)
        try:
            tr_v = f_v.result(timeout=3.0) if f_v else None
        except Exception as exc:  # noqa: BLE001
            self.status["vosk_last_error"] = repr(exc)
        dropped = hallucination_reason(tr_w) if (tr_w and tr_w.text) else None
        tr = tr_w if (tr_w and tr_w.text and not dropped) else tr_v
        if tr is None:
            return SpeechInterpretation(text="", intent="empty")
        self.transcripts.put({"t": utt.t_end, "whisper": tr_w.text if tr_w else None,
                              "vosk": tr_v.text if tr_v else None, "used": tr.model,
                              "asr_ms": round(tr.latency_ms, 1), "whisper_conf": round(tr_w.confidence, 3)
                              if tr_w else None, "dropped": dropped,
                              # for tuning the microphone: how loud the user was, and for how long
                              "peak_db": round(utt.peak_db, 1), "floor_db": round(self.meter.floor_db, 1),
                              "dur_s": round(utt.t_end - utt.t_start, 2)})
        interp = self.understanding.interpret(tr, self.targets_fn(), self.context_fn(), self.pending_fn(),
                                              use_llm=self.use_llm_for_commands)
        return interp

    def _loop(self) -> None:
        while True:
            utt = self._work.get()
            if utt is None:
                return
            try:
                t0 = time.perf_counter()
                interp = self.process(utt)
                interp.latency_ms = (time.perf_counter() - utt.t_end) * 1000.0  # end of speech -> understood
                if interp.intent != "empty":
                    self.results.put(interp)
            except Exception as exc:  # noqa: BLE001
                self.status["last_error"] = repr(exc)
            finally:
                with self._busy_lock:
                    self._busy = max(0, self._busy - 1)
