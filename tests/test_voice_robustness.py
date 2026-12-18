"""Voice in a noisy, talkative room (12 Dec, from the 11 Dec live log)."""
from canvas_app.common.config import TRACKING
from canvas_app.speech.asr import Transcript
from canvas_app.speech.understanding import SpeechUnderstanding

from tests.test_runtime import kinds, make_rt, run, speech
from tests.test_speech_understanding import CMDS, TGTS, CountingLLM, FakeLLM, tr


def test_short_pure_commands_skip_the_llm_even_when_whisper_is_unsure():
    llm = CountingLLM()
    su = SpeechUnderstanding(CMDS, llm)
    for text in ("Undo. Undo.", "undo please", "check blade 7"):
        r = su.interpret(Transcript(text, tr(text).words, 0.44), TGTS)
        assert r.source == "keywords-fast" and r.keyword_backed, text
    assert llm.calls == 0
    su.interpret(Transcript("remove fan blade 7", tr("remove fan blade 7").words, 0.3), TGTS)
    assert llm.calls == 1                     # really poorly heard: still double-checked


def test_long_chatter_without_a_command_word_is_not_a_command():
    hallucinating = FakeLLM({"intent": "command", "command": "remove", "command_confidence": 0.9,
                             "target_mode": "named", "targets": [{"id": "blade_7", "p": 1}], "reply": "ok"})
    su = SpeechUnderstanding(CMDS, hallucinating)
    r = su.interpret(tr("after conversation if you do have a conversation there is a new number"), TGTS)
    assert r.command_probs is None and r.intent == "other"
    r = su.interpret(tr("could you bin blade seven"), TGTS)       # short: the LLM may read paraphrases
    assert r.command_probs and not r.keyword_backed or r.command_probs == {"remove": 1.0}


def test_agreed_command_passes_the_signal_gate_despite_low_word_confidence(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    rt.inject_speech(speech("Undo. Undo.", {"undo": 1.0}, None, mode="none", asr_conf=0.44,
                            understanding_conf=0.95, source="llm+keywords"))
    dec = kinds(run(rt), "decision")[-1]
    assert dec["kind"] == "execute" and dec["best"]["command"] == "undo", dec["reason"]


def test_high_risk_command_heard_only_by_the_llm_asks_first(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    rt.inject_speech(speech("could you deal with blade seven", {"remove": 0.95}, {"blade_7": 0.97},
                            keyword_backed=False, source="llm"))
    ev = run(rt)
    dec = kinds(ev, "decision")[-1]
    assert dec["kind"] == "confirm" and "language model" in dec["reason"]
    assert not kinds(ev, "action")


def test_intent_region_covers_gestures_made_low_in_the_frame():
    x0, y0, x1, y1 = TRACKING.intent_region
    assert y1 >= 0.85 and x0 <= 0.05 and x1 >= 0.95


def test_long_free_phrasing_about_a_part_stays_a_command():
    llm = FakeLLM({"intent": "command", "command": "inspect", "command_confidence": 0.9,
                   "target_mode": "named", "targets": [], "reply": "ok"})
    su = SpeechUnderstanding(CMDS, llm)
    su.set_part_words(TGTS + [__import__("canvas_app.fusion.types", fromlist=["Target"]).Target(
        "egt_2", "EGT probe 2", 0, 0)])
    r = su.interpret(tr("bring up the details for the hot egt probe please"), TGTS)
    assert r.command_probs == {"inspect": 0.9}
    r = su.interpret(tr("in any case the fan of mine says it is high time to go home"), TGTS)
    assert r.command_probs is None                # everyday words only: chatter


def _face_samples(rt, t0, seconds, mouth_fn, face=True):
    from canvas_app.server.runtime import PointerSample
    for k in range(int(seconds / 0.033)):
        t = t0 + k * 0.033
        rt.history.append(PointerSample(t, None, False, None, 0.0, 0.0, face, True, mouth_fn(k) if face else None))


def test_lip_activity_tells_the_user_from_other_voices(tmp_path, monkeypatch):
    from canvas_app.speech.service import LIPS_MIN_ACTIVITY
    rt = make_rt(tmp_path, monkeypatch)
    _face_samples(rt, 100.0, 2.0, lambda k: 0.005 + 0.004 * (k % 3))          # face in view, mouth still
    assert rt.lip_activity(100.2, 1.8 + 100) < LIPS_MIN_ACTIVITY
    _face_samples(rt, 200.0, 2.0, lambda k: 0.02 + 0.15 * (k % 6 > 2))         # talking
    assert rt.lip_activity(200.2, 201.8) > LIPS_MIN_ACTIVITY
    _face_samples(rt, 300.0, 2.0, lambda k: 0.0, face=False)                   # nobody in view: unknown
    assert rt.lip_activity(300.2, 301.8) is None


def test_mouth_openness_ignores_noisy_channels():
    from canvas_app.server.runtime import mouth_openness
    still = {"jawOpen": 0.005, "mouthLowerDownLeft": 0.0, "mouthLowerDownRight": 0.001, "mouthPucker": 0.69}
    assert mouth_openness(still) < 0.01
    assert mouth_openness({}) is None


def test_speech_from_a_still_face_is_dropped():
    import numpy as np
    from canvas_app.speech.asr import Transcript
    from canvas_app.speech.audio import Utterance
    from canvas_app.speech.service import SpeechService
    svc = SpeechService.__new__(SpeechService)        # pipeline only: no microphone, models or threads
    import queue
    from concurrent.futures import ThreadPoolExecutor
    svc._pool, svc.transcripts, svc.status = ThreadPoolExecutor(1), queue.Queue(), {}
    svc.grammar, svc.dropped_not_user = None, 0
    words = tr("remove fan blade 7").words
    svc.asr = type("A", (), {"transcribe": lambda self, a, t: Transcript("remove fan blade 7", words, 0.9)})()
    svc.meter = type("M", (), {"floor_db": -55.0})()
    svc.understanding = SpeechUnderstanding(CMDS)
    svc.targets_fn, svc.context_fn, svc.pending_fn = (lambda: TGTS), (lambda: ""), (lambda: False)
    svc.use_llm_for_commands = False
    utt = Utterance(np.zeros(16000, np.float32), 10.0, 11.0, -30.0)
    svc.speaker_activity_fn = lambda a, b: 0.01
    assert svc.process(utt).intent == "empty"
    assert svc.transcripts.get_nowait()["dropped"].startswith("lips still")
    svc.speaker_activity_fn = lambda a, b: 0.2
    assert svc.process(utt).command_probs == {"remove": 1.0}
    svc.speaker_activity_fn = lambda a, b: None      # no face in view: no judgement, speech kept
    assert svc.process(utt).command_probs == {"remove": 1.0}
    # right after "Hey Nova" (18 Dec: two requests dropped as "lips still 0.021"): the user's request is kept
    svc.speaker_activity_fn = lambda a, b: 0.01
    svc.called_fn = lambda t_start: True
    assert svc.process(utt).command_probs == {"remove": 1.0}
