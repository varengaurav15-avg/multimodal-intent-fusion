"""Speech service: microphone -> utterances -> Whisper (+ Vosk in parallel) -> understanding.

Runs entirely in background threads. The runtime polls `results` for SpeechInterpretation
objects and reads `listening`, `snr_db` and `status` for the UI.
Every part degrades gracefully: no Whisper -> Vosk text; no LLM -> keyword parser;
no microphone -> speech reported as offline, the rest of the system keeps working.
"""
from __future__ import annotations

import concurrent.futures as cf
import math
import queue
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from canvas_app.fusion.types import CommandSpec, Target
from canvas_app.speech.asr import Transcript, WhisperASR, collapse_repeats, hallucination_reason
from canvas_app.speech.audio import AudioHub, NoiseMeter, Utterance, UtteranceSegmenter, normalise_level
from canvas_app.speech.grammar import GrammarRecognizer
from canvas_app.speech.llm import LocalLLM
from canvas_app.speech.understanding import SpeechInterpretation, SpeechUnderstanding


# Lip check (12 Dec): speech is only taken from the person in front of the camera. While an utterance is
# heard, the mouth of the face in view must move (p90 - p10 of runtime.mouth_openness) at least this much;
# a still face means another person in the room is talking. Logged per utterance as "lips" in the asr event.
LIPS_MIN_ACTIVITY = 0.03            # silent face measured ~0.01; untested on many speakers: tune from logs

class SpeechService:
    def __init__(self, commands: Sequence[CommandSpec], vocabulary: List[str],
                 targets_fn: Callable[[], Sequence[Target]], context_fn: Callable[[], str],
                 pending_fn: Callable[[], bool], use_whisper: bool = True, use_llm: bool = True,
                 whisper_model: str = "large-v3-turbo", device: Optional[int] = None,
                 wake_name: str = "nova", asr_prompt: str = "") -> None:
        self.status: Dict[str, str] = {}
        self.targets_fn, self.context_fn, self.pending_fn = targets_fn, context_fn, pending_fn
        # (t_start, t_end) -> lip movement of the face in view, or None if unknown (set by the runtime)
        self.speaker_activity_fn: Optional[Callable[[float, float], Optional[float]]] = None
        self.dropped_not_user = 0
        # wake-word mode: (t_start, t_end) -> may this utterance be acted on? Set by the runtime.
        self.listen_gate_fn: Optional[Callable[[float, float], bool]] = None
        self.dropped_not_called = 0
        self._called_until = -math.inf            # "Hey Nova" alone: the next utterance is the request
        self._looked = False                      # the last utterance was taken by look-to-talk
        # look to talk: (t_start, t_end) -> was the person in front facing the screen? Set by the runtime.
        self.facing_fn: Optional[Callable[[float, float], bool]] = None
        self.look_to_talk = 0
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
        self.asr_prompt = asr_prompt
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
            # semantic end of turn: a whole command already heard -> shorter pause before Whisper
            self.live.judge = lambda text: self.understanding.sounds_complete(
                text, self.targets_fn(), self.pending_fn())
            live = self.live
            self.segmenter.early_end = lambda: live.complete
            self.status["live_captions"] = f"ok ({self.live.model_path.name})"
        except Exception as exc:  # noqa: BLE001 - captions and wake word are optional
            self.live = None
            self.status["live_captions"] = f"unavailable: {exc}"
        progress("live_captions", self.status["live_captions"])
        if self._use_whisper:
            try:
                self.asr = WhisperASR(self._whisper_model)
                self.asr.set_vocabulary(self.vocabulary, self.asr_prompt)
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
        self.last_partial = text                      # logged with the utterance (wake-word tuning)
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
        tr_w: Optional[Transcript] = None
        tr_v: Optional[Transcript] = None
        try:
            tr_w = f_w.result(timeout=6.0) if f_w else None
        except Exception as exc:  # noqa: BLE001
            self.status["whisper_last_error"] = repr(exc)
        # Vosk only when Whisper is not running or just failed: it is never used otherwise (see
        # below), and running it alongside the live-caption recogniser crashed the process (11 Dec).
        if tr_w is None and self.grammar is not None:
            f_v = self._pool.submit(self.grammar.recognise, audio, utt.t_start)
            try:
                tr_v = f_v.result(timeout=3.0)
            except Exception as exc:  # noqa: BLE001
                self.status["vosk_last_error"] = repr(exc)
        dropped = hallucination_reason(tr_w) if (tr_w and tr_w.text) else None
        if not dropped and tr_w and tr_w.text and self.quiet_filler(tr_w.text, utt.peak_db):
            # Whisper's favourite hallucination, from faint room noise: 12 Dec log, a "Thank you." at
            # -55 dB (word conf 0.71, so it passed the filler check) answered an open Yes/No question
            dropped = f"quiet filler {utt.peak_db:.0f} dB"
        if dropped and self._loud_call(tr_w, utt, dropped):
            # "Hey Nova" said clearly but with unsure words (the name, an accent): 12 Dec log, 5 calls in a
            # row were dropped as low confidence (0.10-0.34) at -26..-30 dB and the user got no answer
            dropped = None
        whisper_conf = tr_w.confidence if tr_w else None
        if dropped and self._rescue(tr_w, utt, dropped):
            dropped = None
        # Vosk is only the fallback for when Whisper is not running. When Whisper heard the audio and
        # judged it noise (or heard nothing), Vosk's fixed command grammar forces the same noise or
        # side conversation into command words: live, 82 of 152 utterances took that path and gave
        # "delete delete", "separate", "clear clear" from chatter.
        if tr_w is not None:
            tr = tr_w if (tr_w.text and not dropped) else None
        else:
            tr = tr_v if (tr_v and tr_v.text) else None
        lips = None
        activity_fn = getattr(self, "speaker_activity_fn", None)
        if tr is not None and activity_fn is not None:
            try:
                lips = activity_fn(utt.t_start, utt.t_end)
            except Exception:  # noqa: BLE001 - never lose speech to a failed check
                lips = None
            if lips is not None and lips < LIPS_MIN_ACTIVITY and not self._called(tr, utt):
                # a face is in view and its lips did not move: someone else in the room is talking.
                # Not after the user called the assistant (18 Dec: "Hey Nova" ... "take me to EGT probe 2"
                # dropped twice as "lips still 0.021", on battery at ~8 fps: Nova seemed dead)
                dropped, tr = f"lips still ({lips:.3f})", None
                self.dropped_not_user = getattr(self, "dropped_not_user", 0) + 1
                self.status["not_user_dropped"] = str(self.dropped_not_user)
        live_heard = getattr(self, "last_partial", None)
        self.last_partial = None
        missed_call = False
        self._looked = False
        if tr is not None:
            heard = tr
            dropped, tr = self._wake_gate(tr, utt, dropped, lips)
            # the person in front of the screen (lips moving) gave an order without calling the assistant
            # and look-to-talk could not take it (not facing the screen): show the "Hey Nova" hint
            missed_call = dropped == "not called" and lips is not None and self._sounds_like_order(heard.text)
        timed = tr or tr_w or tr_v
        self.transcripts.put({"lips": None if lips is None else round(lips, 3),"t": utt.t_end, "whisper": tr_w.text if tr_w else None,
                              "vosk": tr_v.text if tr_v else None, "used": tr.model if tr else None,
                              "asr_ms": round(timed.latency_ms, 1) if timed else 0.0,
                              "whisper_conf": round(whisper_conf, 3) if whisper_conf is not None else None,
                              "dropped": dropped, "rescued": bool(tr_w and tr_w.rescued),
                              # for tuning the microphone: how loud the user was, and for how long
                              "peak_db": round(utt.peak_db, 1), "floor_db": round(self.meter.floor_db, 1),
                              "dur_s": round(utt.t_end - utt.t_start, 2), "live": live_heard,
                              "missed_call": missed_call, "look_to_talk": self._looked})
        if tr is None:
            return SpeechInterpretation(text="", intent="empty")
        interp = self.understanding.interpret(tr, self.targets_fn(), self.context_fn(), self.pending_fn(),
                                              use_llm=self.use_llm_for_commands, agent=self._agent_route(tr))
        interp.rescued = bool(getattr(tr, "rescued", False))
        return interp

    def _sounds_like_order(self, text: str) -> bool:
        try:
            from canvas_app.speech.understanding import fix_misheard, normalise_text
            und = self.understanding
            toks = normalise_text(fix_misheard(text))
            return 0 < len(toks) <= 10 and und.parser.command(toks) is not None
        except Exception:  # noqa: BLE001 - only used for a hint
            return False

    def _agent_route(self, tr: Transcript) -> bool:
        """Send requests straight to the assistant (agent)? Only when it can act (agent_fn) and the
        speech was addressed to it: it passed the wake-word gate, or it starts with the name."""
        agent_fn = getattr(self, "agent_fn", None)
        if agent_fn is None or not agent_fn():
            return False
        from canvas_app.speech.live import wake_word_in
        return getattr(self, "listen_gate_fn", None) is not None or wake_word_in(tr.text, getattr(self, "wake_name", "nova"))

    QUIET_FILLERS = {"thank you", "thanks", "thank you very much", "thanks for watching",
                     "thank you for watching", "please subscribe", "bye", "you", "thank you so much"}
    QUIET_FILLER_DB = -46.0                    # the user speaks at about -27..-36 dB peak on this laptop

    @classmethod
    def quiet_filler(cls, text: str, peak_db: float) -> bool:
        norm = " ".join("".join(ch for ch in text.lower() if ch.isalnum() or ch.isspace()).split())
        return norm in cls.QUIET_FILLERS and peak_db < cls.QUIET_FILLER_DB

    CALL_MIN_PEAK_DB = -42.0                   # a low-confidence "Hey Nova" is kept only if this loud
    CALL_MIN_CONF = 0.08

    def _loud_call(self, tr: Transcript, utt: Utterance, dropped: str) -> bool:
        from canvas_app.speech.live import canonical_call, wake_word_in
        name = getattr(self, "wake_name", "nova")
        return (dropped.startswith("low confidence") and tr.confidence >= self.CALL_MIN_CONF
                and utt.peak_db >= self.CALL_MIN_PEAK_DB and wake_word_in(canonical_call(tr.text, name), name))

    # Noisy room (19 Dec logs, ~650 utterances, mostly other people): the user's own short orders were
    # heard RIGHT but dropped: "Undo." 0.06, "Next step." 0.005 at 18 dB above the room, "EGT probe 3."
    # 0.004, "Show me the booster." 0.03 (word confidence collapses on short words in babble), and
    # "Undo. Undo. Undo. ..." / "Next step. Next step. ..." as repetition loops. Such speech is kept when
    # it is loud and its words are one plain order; whether it is acted on is still decided by the
    # wake-word / look-to-talk gate, and a rescued risky (HIGH-tier) order is confirmed first (runtime).
    RESCUE_MIN_PEAK_DB = -44.0                 # the user speaks at about -20..-40 dB peak on this laptop
    RESCUE_MIN_SNR_DB = 8.0                    # and clearly above the room's noise floor

    def _rescue(self, tr: Optional[Transcript], utt: Utterance, dropped: str) -> bool:
        """Keep a transcript the hallucination filter flagged (low word confidence, or a repetition loop of
        one phrase) when it is loud and is one plain order, optionally after "Hey Nova"."""
        if tr is None or not tr.text or not (dropped.startswith("low confidence") or dropped == "repetition loop"):
            return False
        if utt.peak_db < self.RESCUE_MIN_PEAK_DB or utt.peak_db - self.meter.floor_db < self.RESCUE_MIN_SNR_DB:
            return False
        text = tr.text
        if dropped == "repetition loop":
            text = collapse_repeats(text)
            if not text:
                return False
        if getattr(self, "listen_gate_fn", None) is None:
            # always-listening mode has no wake-word gate behind this: the person in front must be talking
            fn = getattr(self, "speaker_activity_fn", None)
            try:
                lips = fn(utt.t_start, utt.t_end) if fn is not None else None
            except Exception:  # noqa: BLE001
                lips = None
            if lips is None or lips < LIPS_MIN_ACTIVITY:
                return False
        try:
            from canvas_app.speech.live import canonical_call
            from canvas_app.speech.understanding import normalise_text, strip_call
            name = getattr(self, "wake_name", "nova")
            order = " ".join(strip_call(normalise_text(canonical_call(text, name)), name))
            if not self.understanding.plain_order(order, self.targets_fn() if self.targets_fn else ()):
                return False
        except Exception:  # noqa: BLE001 - a failed check keeps the drop
            return False
        tr.text, tr.rescued = text, True
        self.rescued = getattr(self, "rescued", 0) + 1
        self.status["rescued"] = str(self.rescued)
        return True

    WAKE_FOLLOW_S = 8.0                        # after a bare "Hey Nova", how long the request may take to start

    def _called(self, tr: Transcript, utt: Utterance) -> bool:
        """Was this speech addressed to the assistant by name: the name in it, or right after a call
        ("Hey Nova" heard here, or the orb tapped / name spotted, as the runtime knows)?"""
        from canvas_app.speech.live import canonical_call, wake_word_in
        name = getattr(self, "wake_name", "nova")
        try:
            if wake_word_in(canonical_call(tr.text, name), name):
                return True
        except Exception:  # noqa: BLE001
            pass
        if utt.t_start < getattr(self, "_called_until", -math.inf):
            return True
        fn = getattr(self, "called_fn", None)
        try:
            return bool(fn(utt.t_start)) if fn is not None else False
        except Exception:  # noqa: BLE001
            return False

    def _looks_at_screen(self, utt: Utterance, lips: Optional[float]) -> bool:
        """Look to talk (like a headset you look at): the person in front faces the screen for most of
        the utterance and their lips move. Unknown (no camera, no face) = no."""
        fn = getattr(self, "facing_fn", None)
        if fn is None or lips is None or lips < LIPS_MIN_ACTIVITY:
            return False
        try:
            return bool(fn(utt.t_start, utt.t_end))
        except Exception:  # noqa: BLE001
            return False

    def _addressed_by_look(self, text: str) -> bool:
        """What look-to-talk accepts without the name: an order ("remove this", "tighten bolt 4") or a
        call for help. Questions, small talk and longer requests still need "Hey Nova" (people chat in
        front of screens: "I told him to remove it later" must not remove anything)."""
        try:
            if self.understanding.plain_order(text, self.targets_fn() if self.targets_fn else ()):
                return True
            from canvas_app.assistant.chat import is_help_request
            return is_help_request(text)
        except Exception:  # noqa: BLE001
            return False

    def _wake_gate(self, tr: Transcript, utt: Utterance, dropped: Optional[str], lips: Optional[float] = None):
        """Wake-word mode (like a phone assistant): speech is acted on only when it starts with the
        assistant's name, follows a bare "Hey Nova", or answers an open question (the runtime's gate).
        Everything else is someone talking in the room: dropped here, before the language model."""
        from canvas_app.speech.live import canonical_call, only_wake_phrase, wake_word_in
        gate = getattr(self, "listen_gate_fn", None)
        if gate is None:
            return dropped, tr
        name = getattr(self, "wake_name", "nova")
        tr.text = canonical_call(tr.text, name)
        if wake_word_in(tr.text, name):
            self._called_until = (utt.t_end + self.WAKE_FOLLOW_S) if only_wake_phrase(tr.text, name) else -math.inf
            return dropped, tr
        try:
            ok = bool(gate(utt.t_start, utt.t_end))
        except Exception:  # noqa: BLE001 - never lose the user's speech to a failed check
            ok = True
        ok = ok or utt.t_start < getattr(self, "_called_until", -math.inf)
        self._looked = False
        if not ok and self._looks_at_screen(utt, lips) and self._addressed_by_look(tr.text):
            # 12 Dec log: 131 sounds, 11 acted on; "Hey Nova" heard as "angela", "handler", "reno", and
            # orders said facing the screen were dropped although they were recognised as orders
            ok = self._looked = True
            self.look_to_talk = getattr(self, "look_to_talk", 0) + 1
            self.status["look_to_talk"] = str(self.look_to_talk)
        if not ok:
            self.dropped_not_called = getattr(self, "dropped_not_called", 0) + 1
            self.status["not_called_dropped"] = str(self.dropped_not_called)
            return "not called", None
        self._called_until = -math.inf              # one request per call
        return dropped, tr

    def _loop(self) -> None:
        while True:
            utt = self._work.get()
            if utt is None:
                return
            try:
                t0 = time.perf_counter()
                interp = self.process(utt)
                interp.t_start, interp.t_end = utt.t_start, utt.t_end
                interp.latency_ms = (time.perf_counter() - utt.t_end) * 1000.0  # end of speech -> understood
                if interp.intent != "empty":
                    self.results.put(interp)
            except Exception as exc:  # noqa: BLE001
                self.status["last_error"] = repr(exc)
            finally:
                with self._busy_lock:
                    self._busy = max(0, self._busy - 1)
