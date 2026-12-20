"""Noisy room (19 Dec logs, ~650 utterances, mostly other people talking): the user's own short orders
were heard right but dropped because Whisper's word confidence collapses in babble."""
import numpy as np

from canvas_app.speech.asr import Transcript, collapse_repeats
from canvas_app.speech.audio import Utterance
from tests.test_runtime import kinds, make_rt, run, speech
from tests.test_speech_understanding import tr
from tests.test_wake_word import service


def heard(svc, text, conf, peak_db=-32.0, t0=10.0):
    svc.asr = type("A", (), {"transcribe": lambda self, a, t: Transcript(text, tr(text).words, conf)})()
    out = svc.process(Utterance(np.zeros(16000, np.float32), t0, t0 + 1.0, peak_db))
    return out, svc.transcripts.get_nowait()


def test_repetition_loop_collapses_to_the_phrase():
    assert collapse_repeats("Undo. Undo. Undo. Undo. Undo. Undo.") == "Undo"
    assert collapse_repeats("Next step. Next step. Next step. Next step. Next step. Next") == "Next step"
    assert collapse_repeats("Next step. Next step. Next step. Next step. Thank you.") == "Next step"
    assert collapse_repeats("Undo. Thank you.") is None                  # said once: nothing repeats
    assert collapse_repeats("we are not there, we are not sure") is None


def test_a_loud_plain_order_with_unsure_words_is_kept():
    svc, _ = service("")
    out, ev = heard(svc, "Hey Nova, undo.", 0.06)                      # 19 Dec: "Undo." 0.06 at -38.7 dB
    assert out.command_probs == {"undo": 1.0} and out.rescued
    assert ev["dropped"] is None and ev["rescued"] and ev["whisper_conf"] == 0.06
    def no_llm(*a, **k):
        raise AssertionError("a rescued plain order must not wait for the language model")
    svc.understanding.llm = type("L", (), {"ready": True, "call": staticmethod(no_llm)})()
    svc.use_llm_for_commands = True
    out, ev = heard(svc, "Hey Nova, inspect fan blade 7.", 0.03, t0=20.0)
    assert out.command_probs == {"inspect": 1.0} and out.target_probs == {"blade_7": 1.0}
    assert out.source == "keywords-fast"                                # no 2-3 s LLM detour


def test_a_whisper_loop_of_one_order_becomes_that_order():
    svc, _ = service("")
    out, ev = heard(svc, "Hey Nova, undo. Undo. Undo. Undo. Undo. Undo.", 0.92)
    assert ev["dropped"] is None and out.command_probs == {"undo": 1.0}


def test_noise_and_room_talk_are_still_dropped():
    svc, _ = service("")
    _, ev = heard(svc, "Hey Nova, undo.", 0.06, peak_db=-50.0)          # faint: not the user
    assert ev["dropped"].startswith("low confidence")
    _, ev = heard(svc, "Undo.", 0.06, peak_db=-50.0 + 5, t0=20.0)
    assert not ev["rescued"]
    for i, text in enumerate(("And then I will go to the next step.", "Okay. Okay. Then come. Come to the window.",
                              "It's a big deal. Some refreys are there.", "Undo. This is the same.")):
        _, ev = heard(svc, text, 0.2, t0=30.0 + 10 * i)
        assert ev["dropped"] and not ev["rescued"], text
    # a rescued order said WITHOUT the name, by nobody facing the screen: still not called
    out, ev = heard(svc, "Undo.", 0.06, t0=80.0)
    assert out.intent == "empty" and ev["dropped"] == "not called"


def test_always_listening_rescues_only_when_the_person_in_front_is_talking():
    svc, _ = service("")
    svc.listen_gate_fn = None
    _, ev = heard(svc, "Undo.", 0.06)
    assert not ev["rescued"]                                            # no face: unknown, keep the drop
    svc.speaker_activity_fn = lambda a, b: 0.08
    out, ev = heard(svc, "Undo.", 0.06, t0=20.0)
    assert ev["rescued"] and out.command_probs == {"undo": 1.0}


def test_a_risky_order_heard_through_noise_is_confirmed_first(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    s = speech("remove fan blade 7", {"remove": 1.0}, {"blade_7": 1.0}, asr_conf=0.06, understanding_conf=0.9)
    s.rescued = True
    rt.inject_speech(s)
    dec = kinds(run(rt), "decision")[-1]
    assert dec["kind"] == "confirm" and "noise" in dec["reason"]
    rt.pending = None
    s = speech("inspect fan blade 7", {"inspect": 1.0}, {"blade_7": 1.0}, asr_conf=0.06, understanding_conf=0.9)
    s.rescued = True
    rt.inject_speech(s)
    assert kinds(run(rt), "decision")[-1]["kind"] == "execute"          # a safe step just runs


def test_take_me_to_a_part_means_inspect():
    from canvas_app.maintenance.scenario import COMMANDS
    from canvas_app.speech.understanding import KeywordParser, normalise_text
    assert KeywordParser(COMMANDS).command(normalise_text("take me to EGT probe 2")) == "inspect"
