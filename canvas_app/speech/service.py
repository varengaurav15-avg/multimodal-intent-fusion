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
from typing import Callable, Dict, List, Optional, Sequence

from canvas_app.fusion.types import CommandSpec, Target
from canvas_app.speech.asr import Transcript, WhisperASR
from canvas_app.speech.audio import AudioHub, NoiseMeter, Utterance, UtteranceSegmenter
from canvas_app.speech.grammar import GrammarRecognizer
from canvas_app.speech.llm import LocalLLM
from canvas_app.speech.understanding import SpeechInterpretation, SpeechUnderstanding


class SpeechService:
    def __init__(self, commands: Sequence[CommandSpec], vocabulary: List[str],
                 targets_fn: Callable[[], Sequence[Target]], context_fn: Callable[[], str],
                 pending_fn: Callable[[], bool], use_whisper: bool = True, use_llm: bool = True,
                 whisper_model: str = "large-v3-turbo", device: Optional[int] = None) -> None:
        self.status: Dict[str, str] = {}
        self.targets_fn, self.context_fn, self.pending_fn = targets_fn, context_fn, pending_fn
        self.results: "queue.Queue[SpeechInterpretation]" = queue.Queue()
        self.transcripts: "queue.Queue[Dict[str, object]]" = queue.Queue()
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
        self.use_llm_for_commands = use_llm
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------ setup
    def load(self, progress: Callable[[str, str], None] = lambda k, v: None) -> None:
        """Load models (slow): call once at startup, reports progress for the pre-flight screen."""
        try:
            self.grammar = GrammarRecognizer(self.vocabulary)
            self.status["vosk"] = f"ok ({self.grammar.model_path.name})"
        except Exception as exc:  # noqa: BLE001
            self.status["vosk"] = f"unavailable: {exc}"
        progress("vosk", self.status["vosk"])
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
                    self.status["llm"] = f"ok ({self.llm.model}, warm-up {w.latency_ms:.0f} ms)" if w.ok \
                        else f"slow/unavailable: {w.error}"
                    self.understanding.llm = self.llm if w.ok else None
                else:
                    self.status["llm"] = "unavailable: no Ollama model installed"
            except Exception as exc:  # noqa: BLE001
                self.status["llm"] = f"unavailable: {exc}"
            progress("llm", self.status["llm"])

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="SpeechWorker", daemon=True)
        self._thread.start()
        try:
            self.hub.start()
            self.status["microphone"] = f"ok ({self.hub.device_name})"
        except Exception as exc:  # noqa: BLE001
            self.status["microphone"] = f"unavailable: {exc}"

    def close(self) -> None:
        self._work.put(None)
        self.hub.close()
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------ live state
    @property
    def listening(self) -> bool:
        return self.segmenter.in_speech

    @property
    def snr_db(self) -> Optional[float]:
        return self.meter.snr_db

    @property
    def noise_floor_db(self) -> float:
        return self.meter.floor_db

    # ------------------------------------------------------------------ pipeline
    def _on_utterance(self, utt: Utterance) -> None:
        self._work.put(utt)

    def process(self, utt: Utterance) -> SpeechInterpretation:
        """Transcribe one utterance (Whisper and Vosk in parallel) and interpret it."""
        f_w = self._pool.submit(self.asr.transcribe, utt.audio, utt.t_start) if self.asr else None
        f_v = self._pool.submit(self.grammar.recognise, utt.audio, utt.t_start) if self.grammar else None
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
        tr = tr_w if (tr_w and tr_w.text and tr_w.no_speech_prob < 0.8) else tr_v
        if tr is None:
            return SpeechInterpretation(text="", intent="empty")
        self.transcripts.put({"t": utt.t_end, "whisper": tr_w.text if tr_w else None,
                              "vosk": tr_v.text if tr_v else None, "used": tr.model,
                              "asr_ms": round(tr.latency_ms, 1)})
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
