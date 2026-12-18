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
        self.data, self.ok, self.calls = data, ok, 0

    def call(self, *a, **k):
        from canvas_app.speech.llm import LLMResult
        self.calls += 1
        return LLMResult(self.ok, self.data, 120.0, "fake", "" if self.ok else "timeout")


def test_llm_merge_agreement_and_disagreement():
    su = SpeechUnderstanding(CMDS, FakeLLM({"intent": "command", "command": "remove", "command_confidence": 0.7,
                                            "target_mode": "named", "targets": [{"id": "blade_7", "p": 1}],
                                            "reply": "Removing fan blade 7."}))
    # phrased so the keyword fast path does not apply ("could" = maybe a question): the LLM is asked
    r = su.interpret(tr("could you bin blade seven"), TGTS)
    assert r.command_probs == {"remove": 1.0} and r.understanding_conf >= 0.9 and max(r.target_probs, key=r.target_probs.get) == "blade_7"
    su = SpeechUnderstanding(CMDS, FakeLLM({"intent": "command", "command": "inspect", "command_confidence": 0.8,
                                            "target_mode": "pointed", "targets": [], "reply": "ok"}))
    r = su.interpret(tr("could you remove this"), TGTS)
    assert abs(r.command_probs["inspect"] - 0.8) < 1e-9 and abs(r.command_probs["remove"] - 0.2) < 1e-9
    assert r.target_probs is None and r.target_mode == "pointed"


def test_llm_failure_falls_back_to_keywords():
    su = SpeechUnderstanding(CMDS, FakeLLM({}, ok=False))
    r = su.interpret(tr("could you take out fan blade 3"), TGTS)
    assert r.source == "keywords" and r.command_probs == {"remove": 1.0} and list(r.target_probs) == ["blade_3"]
    assert r.llm_error == "timeout"


class CountingLLM(FakeLLM):
    def __init__(self):
        super().__init__({"intent": "command", "command": "inspect", "command_confidence": 0.9,
                          "target_mode": "named", "targets": [{"id": "blade_7", "p": 1}], "reply": "ok"})


def test_keyword_fast_path_skips_llm_only_for_plain_commands():
    llm = CountingLLM()
    su = SpeechUnderstanding(CMDS, llm)
    for text in ("remove fan blade 7", "check blade 12", "get rid of this", "undo", "go back"):
        r = su.interpret(tr(text), TGTS)
        assert r.source == "keywords-fast", text
    assert llm.calls == 0
    for text in ("don't remove blade 7 just check it",     # negation / correction
                 "what about blade 7 is it cracked",        # question words
                 "remove 7",                                # blade 7 or bolt 7?
                 "check blade 7 and remove blade 8",        # two commands
                 "remove",                                  # no part, no pointing word
                 "remove this blade 7",                     # pointing AND naming
                 "undo blade 7",                            # part on a command that takes none
                 "please could you very kindly take out the seventh fan blade now"):   # long free phrasing
        before = llm.calls
        su.interpret(tr(text), TGTS)
        assert llm.calls == before + 1, text
    quiet = Transcript("remove fan blade 7", tr("remove fan blade 7").words, 0.35)  # poorly heard (pure commands: < 0.4)
    su.interpret(quiet, TGTS)
    assert llm.calls == 9


def test_specific_part_names_win():
    tg = [Target("egt_2", "EGT probe 2", 0, 0, aliases=("sensor 2", "probe 2")),
          Target("vib_2", "Vibration sensor 2", 0, 0),
          Target("spinner", "Spinner", 0, 0, aliases=("nose cone", "cone")),
          Target("exhaust", "Exhaust cone", 0, 0),
          Target("hpt", "HP turbine", 0, 0, aliases=("high pressure turbine",)),
          Target("lpt", "LP turbine", 0, 0, aliases=("low pressure turbine",)),
          Target("blade_1", "Fan blade 1", 0, 0), Target("blade_7", "Fan blade 7", 0, 0)]
    assert list(KeywordParser.targets(normalise_text("inspect vibration sensor 2"), tg)) == ["vib_2"]
    assert list(KeywordParser.targets(normalise_text("check the exhaust cone"), tg)) == ["exhaust"]
    assert list(KeywordParser.targets(normalise_text("zoom in on the low pressure turbine"), tg)) == ["lpt"]
    assert list(KeywordParser.targets(normalise_text("swap blade seven for a new one"), tg)) == ["blade_7"]


def test_ordinal_targets():
    assert list(KeywordParser.targets(normalise_text("look at the seventh blade"), TGTS)) == ["blade_7"]
    assert list(KeywordParser.targets(normalise_text("the eighteenth blade"), TGTS)) == ["blade_18"]
    su = SpeechUnderstanding(CMDS)
    r = su.interpret(tr("the second one"), TGTS, pending_question=True)   # choice rule still wins
    assert r.intent == "choice" and r.choice == 2


def test_llm_confirm_label_without_question_is_a_command():
    # live run: qwen labelled "can you mark that crack on the seventh blade" as intent=confirm
    data = {"intent": "confirm", "command": "inspect", "command_confidence": 0.95, "target_mode": "named",
            "targets": [{"id": "blade_7", "p": 1.0}], "reply": "Inspecting fan blade 7."}
    r = SpeechUnderstanding(CMDS, FakeLLM(data)).interpret(tr("have a look at the seventh blade"), TGTS)
    assert r.intent == "command" and r.command_probs == {"inspect": 1.0} and list(r.target_probs) == ["blade_7"]
    r = SpeechUnderstanding(CMDS, FakeLLM(data)).interpret(tr("sure thing go for it now"), TGTS, pending_question=True)
    assert r.intent == "confirm"


def test_named_part_beats_llm_pointed():
    # live run: "can you mark that crack on the seventh blade" -> LLM said pointed -> "which part?"
    su = SpeechUnderstanding(CMDS, FakeLLM({"intent": "command", "command": "inspect", "command_confidence": 0.95,
                                            "target_mode": "pointed", "targets": [], "reply": ""}))
    r = su.interpret(tr("check that crack on the seventh blade"), TGTS)
    assert r.target_mode == "named" and list(r.target_probs) == ["blade_7"]
    r = su.interpret(tr("check that one"), TGTS)                  # nothing named: pointing decides
    assert r.target_mode == "pointed" and r.target_probs is None


def test_pronoun_one_is_not_part_1():
    for text in ("remove that one", "bin the cracked one", "take out this one", "the other one"):
        assert KeywordParser.targets(normalise_text(text), TGTS) is None, text
    assert list(KeywordParser.targets(normalise_text("remove blade one"), TGTS)) == ["blade_1"]


def test_llm_cannot_invent_parts():
    su = SpeechUnderstanding(CMDS, FakeLLM({"intent": "command", "command": "remove", "command_confidence": 0.9,
                                            "target_mode": "named", "targets": [{"id": "rocket_booster", "p": 1}],
                                            "reply": ""}))
    r = su.interpret(tr("remove the rocket booster"), TGTS)
    assert r.target_probs is None


def test_plural_part_names_match():
    tgts = TGTS + [Target("exhaust", "Exhaust cone", 0.9, 0.5)]
    assert list(KeywordParser.targets(normalise_text("inspect the exhausts"), tgts)) == ["exhaust"]
    assert list(KeywordParser.targets(normalise_text("check the blades seven"), TGTS)) == ["blade_7"]


def test_wh_question_is_not_an_order():
    # benchmark error: "what should I do next" executed next_step (the LLM also said command)
    cmds = CMDS + [CommandSpec("next_step", needs_target=False, synonyms=("next", "next step"))]
    su = SpeechUnderstanding(cmds, FakeLLM({"intent": "command", "command": "next_step", "command_confidence": 0.8,
                                            "target_mode": "none", "targets": [], "reply": ""}))
    r = su.interpret(tr("what should I do next"), TGTS)
    assert r.intent == "question" and not r.command_probs
    r = SpeechUnderstanding(cmds).interpret(tr("how do I remove blade 7"), TGTS)       # keywords only
    assert r.intent == "question" and not r.command_probs
    # polite orders still work
    r = SpeechUnderstanding(cmds).interpret(tr("could you remove blade 7"), TGTS)
    assert r.command_probs == {"remove": 1.0}


def test_call_to_the_assistant_is_not_the_request():
    # "Nova, what should I do next" must stay a question (the name used to hide the wh-word)
    from canvas_app.speech.understanding import strip_call
    cmds = CMDS + [CommandSpec("next_step", needs_target=False, synonyms=("next", "next step"))]
    su = SpeechUnderstanding(cmds)
    r = su.interpret(tr("Nova what should I do next"), TGTS)
    assert r.intent == "question" and not r.command_probs
    r = su.interpret(tr("hey nova remove blade 7"), TGTS)
    assert r.command_probs == {"remove": 1.0} and r.target_probs == {"blade_7": 1.0}
    r = su.interpret(tr("Hey Nova"), TGTS)                      # just the call: wait for the request
    assert r.intent == "other" and r.source == "wake" and not r.command_probs
    assert strip_call(["okay", "remove", "it"]) == ["okay", "remove", "it"]    # no name: keep "okay"
    assert strip_call(["ok", "nova", "undo"]) == ["undo"]


def test_clear_question_skips_the_understanding_llm():
    llm = FakeLLM({"intent": "question", "command": None, "command_confidence": 0.0,
                   "target_mode": "none", "targets": [], "reply": ""})
    r = SpeechUnderstanding(CMDS, llm).interpret(tr("what is the torque for blade 7"), TGTS)
    assert r.intent == "question" and r.source == "keywords-fast" and not r.command_probs
    assert llm.calls == 0
    r = SpeechUnderstanding(CMDS, llm).interpret(tr("Nova what is the torque"), TGTS, pending_question=True)
    assert r.intent == "question" and llm.calls == 0          # a yes/no offer pending doesn't change that
