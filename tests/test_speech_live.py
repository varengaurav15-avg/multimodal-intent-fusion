"""Fixes from the first live run: Whisper noise hallucinations, LLM warm-up retry,
power-source pre-flight."""
import concurrent.futures as cf
import queue

import numpy as np

from canvas_app.fusion.types import CommandSpec, Target
from canvas_app.speech.asr import Transcript, Word, hallucination_reason
from canvas_app.speech.audio import Utterance
from canvas_app.speech.llm import LLMResult
from canvas_app.speech.service import SpeechService
from canvas_app.speech.understanding import SpeechUnderstanding

CMDS = [CommandSpec("inspect", synonyms=("check", "look at"))]
TGTS = [Target("blade_7", "Fan blade 7", 0.5, 0.5)]


def tr(text, conf, no_speech=0.0, model="whisper"):
    words = [Word(w, 0.3 * i, 0.3 * i + 0.25, conf) for i, w in enumerate(text.split())]
    return Transcript(text, words, conf, no_speech, 400.0, model)


def test_hallucinations_dropped_real_speech_kept():
    # exactly what the live run produced from room noise
    assert hallucination_reason(tr("you", 0.15))
    assert hallucination_reason(tr("uh", 0.012))
    assert hallucination_reason(tr("the there", 0.1))
    assert hallucination_reason(tr("Thank you.", 0.5))
    assert hallucination_reason(tr("inspect blade seven", 0.9, no_speech=0.85))
    assert hallucination_reason(tr("the there " * 7, 0.458)) == "repetition loop"
    assert hallucination_reason(tr("inspect blade seven", 0.85)) is None
    assert hallucination_reason(tr("thank you", 0.9)) is None        # clearly spoken: keep


class _Sync:
    """Stands in for the thread pool: runs the job immediately."""
    def submit(self, fn, *a):
        f = cf.Future()
        f.set_result(fn(*a))
        return f


def _service(whisper_tr, vosk_tr):
    svc = object.__new__(SpeechService)
    svc._pool = _Sync()
    svc.asr = type("A", (), {"transcribe": lambda self, a, t: whisper_tr})()
    svc.grammar = type("G", (), {"recognise": lambda self, a, t: vosk_tr})()
    svc.status, svc.transcripts = {}, queue.Queue()
    svc.understanding = SpeechUnderstanding(CMDS)
    svc.targets_fn, svc.context_fn, svc.pending_fn = (lambda: TGTS), (lambda: ""), (lambda: False)
    svc.use_llm_for_commands = False
    from canvas_app.speech.audio import NoiseMeter
    svc.meter = NoiseMeter()
    return svc


def test_hallucinated_whisper_falls_back_to_vosk():
    utt = Utterance(np.zeros(1600, np.float32), 0.0, 0.1, -30.0)
    svc = _service(tr("you", 0.1), tr("", 0.0, model="vosk"))
    assert svc.process(utt).intent == "empty"
    asr = svc.transcripts.get_nowait()
    assert asr["used"] == "vosk" and asr["dropped"].startswith("low confidence")
    svc = _service(tr("inspect blade seven", 0.9), tr("inspect blade seven", 0.8, model="vosk"))
    r = svc.process(utt)
    assert r.command_probs == {"inspect": 1.0} and svc.transcripts.get_nowait()["dropped"] is None


class _SlowThenReadyLLM:
    model, ready = "fake", True

    def __init__(self, fails):
        self.fails = fails

    def warmup(self):
        self.fails -= 1
        return LLMResult(self.fails < 0, {}, 250.0, "fake", "" if self.fails < 0 else "timeout")


def test_llm_attached_after_slow_warmup():
    svc = object.__new__(SpeechService)
    svc.status, svc.understanding = {}, SpeechUnderstanding(CMDS)
    svc.llm = _SlowThenReadyLLM(fails=2)
    seen = []
    svc._llm_retry(lambda k, v: seen.append((k, v)), interval_s=0.0, attempts=5)
    assert svc.understanding.llm is svc.llm and seen and seen[-1][1].startswith("ok")


def test_llm_gives_up_after_attempts():
    svc = object.__new__(SpeechService)
    svc.status, svc.understanding = {}, SpeechUnderstanding(CMDS)
    svc.llm = _SlowThenReadyLLM(fails=99)
    svc._llm_retry(lambda k, v: None, interval_s=0.0, attempts=3)
    assert svc.understanding.llm is None and svc.status["llm"].startswith("unavailable")


def test_power_preflight(monkeypatch):
    import canvas_app.common.power as power
    monkeypatch.setattr(power, "on_ac_power", lambda: (False, 17))
    assert power.power_preflight()[0] == "warn"
    monkeypatch.setattr(power, "on_ac_power", lambda: (True, 80))
    assert power.power_preflight() == ("ok", "plugged in, battery 80%")


def test_own_voice_is_ignored_while_the_ui_speaks():
    import threading
    svc = object.__new__(SpeechService)       # the constructor opens the microphone: set only what's used
    svc._tts_lock, svc._tts_on_since, svc._tts_spans = threading.Lock(), None, []
    svc._work, svc.status, svc.dropped_own_voice = queue.Queue(), {}, 0
    svc._busy, svc._busy_lock = 0, threading.Lock()
    utt = lambda a, b: Utterance(np.zeros(160, np.float32), a, b, -20.0)  # noqa: E731
    svc._on_utterance(utt(1.0, 2.0))                     # nobody speaking: kept
    svc.set_speaking(True, now=10.0)
    svc._on_utterance(utt(10.5, 11.5))                   # during the UI's speech: dropped
    svc.set_speaking(False, now=12.0)
    svc._on_utterance(utt(12.3, 13.0))                   # speaker echo just after: dropped
    svc._on_utterance(utt(14.0, 15.0))                   # the user answers afterwards: kept
    svc.set_speaking(True, now=20.0)                     # UI forgets to say it stopped...
    svc._on_utterance(utt(45.0, 46.0))                   # ...the mic is back after 20 s
    assert svc._work.qsize() == 3 and svc.dropped_own_voice == 2
    assert svc.processing                                # heard, not yet understood: the UI shows "thinking"


def test_quiet_voice_is_not_cut_into_fragments_and_gets_gain():
    # a quiet voice that dips a few dB between words used to split into many tiny utterances
    from canvas_app.speech.audio import BLOCK, SAMPLE_RATE, NoiseMeter, UtteranceSegmenter, normalise_level
    rng = np.random.default_rng(0)
    out = []
    seg = UtteranceSegmenter(out.append, NoiseMeter())
    block = lambda db: (rng.standard_normal(BLOCK) * 10 ** (db / 20)).astype(np.float32)  # noqa: E731
    t = 0.0
    for _ in range(60):                                   # room: -66 dBFS
        seg.push(block(-66), t); t += BLOCK / SAMPLE_RATE
    for k in range(60):                                   # speech around -52 dBFS, dips to -56 between words
        seg.push(block(-52 if k % 8 < 5 else -56), t); t += BLOCK / SAMPLE_RATE
    for _ in range(30):
        seg.push(block(-66), t); t += BLOCK / SAMPLE_RATE
    assert len(out) == 1 and out[0].t_end - out[0].t_start > 1.8
    quiet = (np.sin(np.linspace(0, 200, 16000)) * 0.05).astype(np.float32)
    assert 0.45 < np.max(np.abs(normalise_level(quiet))) <= 0.99            # brought up to a normal level
    whisper = quiet * 0.01
    assert np.max(np.abs(normalise_level(whisper))) < 0.01                  # gain capped at +24 dB (noise)
    assert np.allclose(normalise_level(quiet * 60), quiet * 60)  # already loud: untouched
