"""Nova's reminders and timers (13 Dec): "Hey Nova, remind me in 10 minutes to re-check the torque"."""
import time

from canvas_app.assistant.tools import duration_text, reminder_text, tool_specs
from canvas_app.maintenance.scenario import COMMANDS, PARTS
from canvas_app.speech.understanding import SpeechUnderstanding
from tests.test_agent import agent
from tests.test_runtime import drain, kinds, make_rt
from tests.test_speech_understanding import CMDS, TGTS, CountingLLM, tr


def said(events):
    return [e["text"] for e in kinds(events, "assistant") if e.get("topic") == "reminder"]


def test_reminder_tools_exist_and_texts_read_well():
    names = [t["function"]["name"] for t in tool_specs(COMMANDS, list(PARTS))]
    assert "set_reminder" in names and "cancel_reminders" in names
    assert duration_text(0.5) == "30 seconds" and duration_text(1) == "1 minute"
    assert duration_text(10) == "10 minutes" and duration_text(90) == "1 hour 30 minutes"
    assert duration_text(60) == "1 hour"
    assert reminder_text("  to re-check the torque on bolt 4. ") == "re-check the torque on bolt 4"
    # a plain timer (live: the model wrote "set a 30 second timer" as the text)
    for t in ("set a 30 second timer", "timer", "", None, "5 minute timer", "a timer for 5 minutes", "alarm"):
        assert reminder_text(t) == "", t
    assert reminder_text("check the timer on the oven") == "check the timer on the oven"


def test_plain_timer_says_its_time_is_up(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    now = time.perf_counter()
    assert rt.set_reminder(0.5, "set a 30 second timer", now) == "Done: timer set for 30 seconds."
    assert "in 30 seconds: timer" in rt._facts()
    rt.tick(now + 30.5)
    assert said(drain(rt)) == ["Your 30 second timer is done."]


def test_reminder_is_set_by_the_agent_and_said_when_due(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    agent(rt, [[("tool", "set_reminder", {"minutes": 5, "text": "re-check the torque on fan case bolt 4"})],
               [("text", "Okay, in 5 minutes.")]])
    rt.assistant.ask("remind me in 5 minutes to re-check the torque on bolt 4", "Varun", wait=True)
    ev = drain(rt)
    assert [e for e in kinds(ev, "action")] == []                 # nothing done now
    assert len(rt._reminders) == 1
    assert "in 5 minutes: re-check the torque" in rt._facts()      # Nova knows what is set
    due = rt._reminders[0][0]
    rt.tick(due - 1.0)
    assert said(drain(rt)) == []
    rt.proactive.muted = True                                      # asked for by the user: said even when muted
    rt.tick(due + 0.1)
    ev = drain(rt)
    assert said(ev) == ["Reminder: Re-check the torque on fan case bolt 4. Shall I open it?"]
    assert rt._reminders == [] and "No reminders set." in rt._facts()


def test_reminder_waits_for_nova_to_finish_talking(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    now = time.perf_counter()
    assert rt.set_reminder(0.5, "check the oven", now).startswith("Done: I'll remind you in 30 seconds")
    rt._tts_on = True
    rt.tick(now + 31.0)
    assert said(drain(rt)) == []                                    # still talking: wait a little
    rt.tick(now + 30.0 + rt.REMINDER_LATE_S + 0.5)
    assert said(drain(rt)) == ["Reminder: Check the oven."]         # but not for ever


def test_bad_reminders_are_refused_and_cancel_clears(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    now = time.perf_counter()
    assert rt.set_reminder("soon", "x", now).startswith("Failed")
    assert rt.set_reminder(0, "x", now).startswith("Failed")
    assert rt.set_reminder(10_000, "x", now).startswith("Failed")
    assert rt.set_reminder(float("nan"), "x", now).startswith("Failed")
    for k in range(5):
        assert rt.set_reminder(k + 1, f"thing {k}", now).startswith("Done")
    assert rt.set_reminder(9, "one too many", now).startswith("Failed")
    assert [w for _, w, _ in rt._reminders][:2] == ["thing 0", "thing 1"]     # soonest first
    # only when the user asked (live: the model cancelled them all after setting a new one)
    assert rt._tool("cancel_reminders", {}, "remind me in an hour to call the shift lead").startswith("Failed")
    assert len(rt._reminders) == 5
    assert rt._tool("cancel_reminders", {"about": "thing 3"}, "cancel thing 3").startswith("Done: cancelled 1 (thing 3)")
    assert rt._tool("cancel_reminders", {}, "cancel my reminders").startswith("Done: cancelled 4")
    assert rt._reminders == []


def test_cancel_only_the_one_named(tmp_path, monkeypatch):
    # live, 13 Dec: "actually forget the timer" also cancelled "call the shift lead"
    rt = make_rt(tmp_path, monkeypatch)
    now = time.perf_counter()
    rt.set_reminder(0.5, "set a 30 second timer", now)
    rt.set_reminder(60, "call the shift lead", now)
    assert rt._tool("cancel_reminders", {"about": "the timer"}, "actually forget the timer").startswith("Done: cancelled 1")
    assert [w for _, w, _ in rt._reminders] == ["call the shift lead"]
    assert rt._tool("cancel_reminders", {"about": "oven"}, "cancel the oven one").startswith("Failed")
    assert rt._tool("cancel_reminders", {"about": "shift lead"}, "cancel the shift lead one").startswith("Done")
    assert rt._reminders == []


def test_remind_me_later_is_never_done_now():
    # "check bolt 7" alone takes the keyword fast path and inspects at once; asking for it later must not
    llm = CountingLLM()
    su = SpeechUnderstanding(CMDS, llm)
    assert su.interpret(tr("check bolt 7"), TGTS).source == "keywords-fast"
    r = su.interpret(tr("remind me in 5 minutes to check bolt 7"), TGTS, agent=True)
    assert r.source == "agent" and r.command_probs is None


def test_later_request_goes_to_the_agent_even_when_read_as_a_command(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    assert rt._multi_step("in 10 minutes check bolt 4")
    assert rt._multi_step("set a timer for 5 minutes")
    assert not rt._multi_step("check bolt 4")


def test_cancel_tool_is_only_offered_when_the_user_asks_to_cancel(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    offered = []

    class Spy:
        ready = True

        def stream_tools(self, messages, tools, **kw):
            offered.append({t["function"]["name"] for t in tools})
            yield ("text", "Okay.")

    rt.assistant.llm_fn = lambda: Spy()
    rt.assistant.ask("remind me in an hour to call the shift lead", "Varun", wait=True)
    rt.assistant.ask("actually forget the timer", "Varun", wait=True)
    assert "set_reminder" in offered[0] and "cancel_reminders" not in offered[0]
    assert "cancel_reminders" in offered[1]


def test_a_looping_model_sets_one_reminder_and_still_answers(tmp_path, monkeypatch):
    # live, 13 Dec: qwen3.5:4b called set_reminder 5 times for one request, then "I couldn't do that."
    rt = make_rt(tmp_path, monkeypatch)
    call = ("tool", "set_reminder", {"minutes": 60, "text": "call the shift lead"})
    agent(rt, [[call], [call], [call], [call], [call]])
    rt.assistant.ask("remind me in an hour to call the shift lead", "Varun", wait=True)
    ev = drain(rt)
    assert [w for _, w, _ in rt._reminders] == ["call the shift lead"]
    done = [e for e in kinds(ev, "assistant") if e["state"] == "done"][-1]
    assert done["text"] == "I'll remind you in 1 hour: call the shift lead."
    # and a second identical request later is not a duplicate either
    assert rt.set_reminder(60, "call the shift lead", rt._reminders[0][0] - 3600 + 5).startswith("Done: that reminder")
    assert len(rt._reminders) == 1


# ---------------------------------------------------------------- help for a lost stranger (13 Dec)
def test_help_requests_explain_and_never_act(tmp_path, monkeypatch):
    from canvas_app.assistant.chat import _clean, is_help_request
    from tests.test_runtime import speech
    for t in ("help", "Hey Nova, help", "I don't know what to do", "I'm lost", "how does this work?", "what can I say"):
        assert is_help_request(t), t
    for t in ("help me remove blade 7", "inspect blade 7", "the help desk is closed"):
        assert not is_help_request(t), t
    rt = make_rt(tmp_path, monkeypatch)
    asked = []
    rt.assistant.ask = lambda text, user, wait=False, read_only=False: asked.append((text, read_only))
    rt._on_speech(speech("help", None, None, intent="other", source="agent"), time.perf_counter())
    assert asked == [("help", True)]                     # look-ups only: live, "help" inspected fan blade 7
    # and Nova never says its own wake phrase at the start of an answer
    assert _clean("Hey Nova, start each request with the name.") == "Start each request with the name."
    assert _clean('Say "Hey Nova" first.') == 'Say "Hey Nova" first.'


def test_long_answers_stop_after_four_spoken_sentences(tmp_path, monkeypatch):
    # live, 13 Dec: "give me a status update" read out a whole list (~8 sentences)
    rt = make_rt(tmp_path, monkeypatch)
    long = " ".join(f"Sentence {k} is here." for k in range(1, 9)) + "\n\n- a list item"
    agent(rt, [[("text", w + " ") for w in long.split(" ")]])
    rt.assistant.ask("give me a status update", "Varun", wait=True)
    ev = kinds(drain(rt), "assistant")
    spoken = [e["sentence"] for e in ev if e.get("sentence")]
    assert spoken == [f"Sentence {k} is here." for k in range(1, 5)]
    assert ev[-1]["state"] == "done" and ev[-1]["text"].count("Sentence") == 4 and "\n" not in ev[-1]["text"]


def test_which_and_what_questions_with_a_noun_are_questions():
    from canvas_app.speech.understanding import is_wh_question, normalise_text
    for q in ("which fault is the most urgent", "what torque does bolt 4 need", "what should I do next",
              "which part is loose"):
        assert is_wh_question(normalise_text(q)), q
    for c in ("inspect blade 7", "what about this one", "remove what is left of blade 7"):
        assert not is_wh_question(normalise_text(c)), c


# ---------------------------------------------------------------- questions are asked aloud (13 Dec)
def test_open_questions_are_said_in_a_few_words(tmp_path, monkeypatch):
    from canvas_app.fusion.types import Candidate
    from canvas_app.server.runtime import Pending
    from canvas_app.fusion.engine import Decision
    now = time.perf_counter()
    dec = Decision("confirm", "", None, None, [], {}, {}, 0, 0, 0, 0, now)
    q = lambda kind, opts: make_rt.__globals__["Runtime"].question_text(Pending(kind, dec, opts, now, now + 9))
    assert q("confirm", [Candidate("remove", "egt_2")]) == "Remove EGT probe 2?"
    assert q("confirm", [Candidate("reset", None)]) == "Reset?"
    assert q("ask_target", []) == "Which part?"
    assert q("clarify", [Candidate("inspect", "blade_7"), Candidate("inspect", "blade_8")]) == "Fan blade 7 or Fan blade 8?"
    assert q("clarify", [Candidate("remove", "blade_7"), Candidate("inspect", "blade_7")]) == \
        "Remove Fan blade 7, or inspect Fan blade 7?"
    assert q("suggest", [Candidate("inspect", "blade_7")]) is None      # offers are already spoken


def test_a_spoken_command_that_needs_a_part_gets_a_spoken_question(tmp_path, monkeypatch):
    from tests.test_runtime import run, speech
    rt = make_rt(tmp_path, monkeypatch)
    rt.inject_speech(speech("remove", {"remove": 0.95}, None, mode="none"))
    ev = run(rt)
    assert rt.pending is not None and rt.pending.kind == "ask_target"
    assert [e["text"] for e in kinds(ev, "assistant") if e.get("topic") == "question"] == ["Which part to remove?"]


def test_nova_can_zoom_and_turn_the_view(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    for view, field, value in (("zoom_in", "zoom", 1), ("zoom_out", "zoom", -1), ("turn_left", "rotate", 45),
                               ("turn_around", "rotate", 180), ("xray_on", "xray", True), ("home", "home", True)):
        assert rt._tool("set_view", {"view": view}, "x").startswith("Done:")
        assert kinds(drain(rt), "view")[-1][field] == value
    assert rt._tool("set_view", {"view": "fly"}, "x").startswith("Failed")


def test_a_reminder_about_a_part_offers_to_open_it(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    now = time.perf_counter()
    rt.set_reminder(1, "re-check the torque on fan case bolt 4", now)
    rt.tick(now + 60.5)
    ev = drain(rt)
    assert said(ev) == ["Reminder: Re-check the torque on fan case bolt 4. Shall I open it?"]
    assert rt.pending is not None and rt.pending.kind == "suggest"
    assert (rt.pending.options[0].command, rt.pending.options[0].target) == ("inspect", "bolt_4")
    rt.pending = None
    rt.set_reminder(1, "call the shift lead", now)                   # no part: just the reminder
    rt.tick(now + 60.5)
    assert said(drain(rt)) == ["Reminder: Call the shift lead."] and rt.pending is None


def test_a_faint_command_is_answered_aloud_and_the_repeat_needs_no_name(tmp_path, monkeypatch):
    from tests.test_runtime import run, speech
    rt = make_rt(tmp_path, monkeypatch)
    rt.inject_speech(speech("mark blade 7", {"mark": 1.0}, {"blade_7": 1.0}, asr_conf=0.25, understanding_conf=0.3))
    ev = run(rt)
    dec = kinds(ev, "decision")[-1]
    assert dec["kind"] == "ignore" and dec["reason"] == "signal too weak", dec["reason"]
    assert [e["text"] for e in kinds(ev, "assistant") if e.get("topic") == "question"] == ["Sorry, say that again?"]
    assert rt.speech_open(time.perf_counter())             # the repeat is heard without "Hey Nova"


def test_part_ids_written_loosely_by_the_model_still_work(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    assert rt.resolve_part("blade_9") == "blade_9"
    assert rt.resolve_part("fan blade 9") == "blade_9" and rt.resolve_part("Blade-9") == "blade_9"
    assert rt.resolve_part("EGT probe 2") == "egt_2"
    assert rt.resolve_part("the moon") == "the moon"                       # unknown: reported by the caller
    assert rt._tool("part_info", {"part": "fan case bolt 4"}, "x").startswith("Fan case bolt 4: part number")
    assert rt._tool("part_info", {"part": "the moon"}, "x").startswith("Failed")
