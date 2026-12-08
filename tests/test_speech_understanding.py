"""Speech understanding without a microphone or LLM: rules, keyword parser, LLM merge."""
from canvas_app.fusion.types import CommandSpec, Target
from canvas_app.speech.asr import Transcript, Word
from canvas_app.speech.understanding import KeywordParser, SpeechUnderstanding, normalise_text

CMDS = [CommandSpec("remove", synonyms=("take out", "get rid of", "delete", "bin")),
        CommandSpec("inspect", synonyms=("check", "look at", "show me")),
        CommandSpec("undo", needs_target=False, synonyms=("go back", "revert"))]
TGTS = [Target(f"blade_{i}", f"Fan blade {i}", 0.1 * i, 0.5) for i in range(1, 19)] + \
       [Target("bolt_7", "Fan case bolt 7", 0.2, 0.2), Target("spinner", "Spinner", 0.5, 0.5, aliases=("nose cone",))]


def tr(text, t0=10.0):
    words = [Word(w, t0 + 0.3 * i, t0 + 0.3 * i + 0.25, 0.9) for i, w in enumerate(text.split())]
    return Transcript(text, words, 0.9)


def test_numbers():
    assert normalise_text("Remove blade twenty four") == ["remove", "blade", "24"]
    assert normalise_text("the 7th blade") == ["the", "7", "blade"]


def test_keyword_targets_exact_number():
    tp = KeywordParser.targets(normalise_text("remove fan blade 7"), TGTS)
    assert list(tp) == ["blade_7"]
    tp = KeywordParser.targets(normalise_text("check the nose cone"), TGTS)
    assert list(tp) == ["spinner"]
    tp = KeywordParser.targets(normalise_text("remove 7"), TGTS)
    assert set(tp) == {"blade_7", "bolt_7"}         # ambiguous on purpose -> engine will ask


def test_rules_and_deictic():
    su = SpeechUnderstanding(CMDS)
    assert su.interpret(tr("yes"), TGTS).intent == "confirm"
    assert su.interpret(tr("no don't"), TGTS).intent == "cancel"
    r = su.interpret(tr("the second one"), TGTS, pending_question=True)
    assert r.intent == "choice" and r.choice == 2
    r = su.interpret(tr("get rid of this"), TGTS)
    assert r.command_probs == {"remove": 1.0} and r.target_mode == "pointed"
    assert abs(r.deictic_time - (10.9 + 0.125)) < 1e-6   # "this" is the 4th word


class FakeLLM:
    ready = True

    def __init__(self, data, ok=True):
        self.data, self.ok = data, ok

    def call(self, *a, **k):
        from canvas_app.speech.llm import LLMResult
        return LLMResult(self.ok, self.data, 120.0, "fake", "" if self.ok else "timeout")


def test_llm_merge_agreement_and_disagreement():
    su = SpeechUnderstanding(CMDS, FakeLLM({"intent": "command", "command": "remove", "command_confidence": 0.7,
                                            "target_mode": "named", "targets": [{"id": "blade_7", "p": 1}],
                                            "reply": "Removing fan blade 7."}))
    r = su.interpret(tr("bin blade seven"), TGTS)
    assert r.command_probs == {"remove": 1.0} and r.understanding_conf >= 0.9 and max(r.target_probs, key=r.target_probs.get) == "blade_7"
    su = SpeechUnderstanding(CMDS, FakeLLM({"intent": "command", "command": "inspect", "command_confidence": 0.8,
                                            "target_mode": "pointed", "targets": [], "reply": "ok"}))
    r = su.interpret(tr("remove this"), TGTS)
    assert abs(r.command_probs["inspect"] - 0.8) < 1e-9 and abs(r.command_probs["remove"] - 0.2) < 1e-9
    assert r.target_probs is None and r.target_mode == "pointed"


def test_llm_failure_falls_back_to_keywords():
    su = SpeechUnderstanding(CMDS, FakeLLM({}, ok=False))
    r = su.interpret(tr("please take out fan blade 3"), TGTS)
    assert r.source == "keywords" and r.command_probs == {"remove": 1.0} and list(r.target_probs) == ["blade_3"]
    assert r.llm_error == "timeout"


def test_llm_cannot_invent_parts():
    su = SpeechUnderstanding(CMDS, FakeLLM({"intent": "command", "command": "remove", "command_confidence": 0.9,
                                            "target_mode": "named", "targets": [{"id": "rocket_booster", "p": 1}],
                                            "reply": ""}))
    r = su.interpret(tr("remove the rocket booster"), TGTS)
    assert r.target_probs is None
