"""The assistant: open conversation (streamed, grounded, interruptible) and proactive nudges."""
import time

from canvas_app.assistant.chat import Assistant, facts_text, is_addressed, quiet_request
from canvas_app.assistant.proactive import ProactiveContext, ProactiveMonitor
from canvas_app.maintenance.scenario import PARTS, WorkOrder
from canvas_app.server.runtime import GestureInput
from tests.test_runtime import drain, kinds, make_rt, run, speech

NAMES = {p: PARTS[p].name for p in PARTS}


# ------------------------------------------------------------------ chat
class StreamLLM:
    ready = True

    def __init__(self, pieces):
        self.pieces, self.seen = pieces, None

    def stream(self, messages):
        self.seen = messages
        yield from self.pieces


def _collect():
    events = []
    return events, (lambda type_, **kw: events.append(dict(kw, type=type_)))


def test_answer_is_streamed_sentence_by_sentence_and_remembered():
    llm = StreamLLM(["The next step ", "is to inspect fan blade 7. ", "It has a crack ", "near the root."])
    events, emit = _collect()
    a = Assistant(lambda: llm, lambda: "FACTS-HERE", emit, lambda q: "fallback")
    a.ask("what's next?", "Varun", wait=True)
    said = [e["sentence"] for e in events if e["state"] == "partial"]
    assert said == ["The next step is to inspect fan blade 7.", "It has a crack near the root."]
    done = events[-1]
    assert done["state"] == "done" and done["source"] == "llm" and done["text"].endswith("near the root.")
    assert "FACTS-HERE" in llm.seen[0]["content"] and "Varun" in llm.seen[0]["content"]
    llm2 = StreamLLM(["Sure."])
    a.llm_fn = lambda: llm2
    a.ask("and after that?", "Varun", wait=True)
    roles = [m["role"] for m in llm2.seen]
    assert roles == ["system", "user", "assistant", "user"]          # conversation memory
    assert not a.answering


def test_no_llm_falls_back_and_cancel_stops_old_answer():
    events, emit = _collect()
    a = Assistant(lambda: None, lambda: "", emit, lambda q: "The current step is X.")
    a.ask("hello", wait=True)
    assert events[-1]["state"] == "done" and events[-1]["source"] == "fallback"

    class Slow(StreamLLM):
        def stream(self, messages):
            yield "First sentence. "
            a.cancel()                                   # the user starts talking
            yield "Second sentence. "
    events.clear()
    a.llm_fn = lambda: Slow([])
    a.ask("tell me everything", wait=True)
    assert not [e for e in events if e["state"] == "done"]              # interrupted: no final answer
    assert [e["sentence"] for e in events if e["state"] == "partial"] == ["First sentence."]


def test_small_helpers():
    assert is_addressed("Nova, what time is it?") and not is_addressed("innovation is great")
    assert quiet_request("okay be quiet now") is True and quiet_request("you can talk again") is False
    assert quiet_request("remove blade 7") is None
    w = WorkOrder().state()
    f = facts_text("CTX", w["sensors"], NAMES, [], ("Varun", "technician"), "blade_7")
    assert "OVER LIMIT" in f and "EGT probe 2" in f and "Fan blade 7" in f


# ------------------------------------------------------------------ proactive (pure logic)
def _ctx(work, **kw):
    return ProactiveContext(work.state(), NAMES, **kw)


def test_greeting_then_sensor_alert_once_with_offer():
    work, m = WorkOrder(), ProactiveMonitor()
    n = m.check(100.0, _ctx(work))
    assert n.kind == "welcome" and "assistant" in n.text                 # guest greeting first
    assert m.check(101.0, _ctx(work)) is None                            # 6 s gap before safety
    n = m.check(107.0, _ctx(work))
    assert n.kind == "safety" and "EGT probe 2" in n.text and n.suggestion == ("inspect", "egt_2")
    later = m.check(140.0, _ctx(work))
    assert later is None or later.kind != "safety"                      # no repeat alert within 5 min
    # nobody in front of the camera / busy: silence
    m2 = ProactiveMonitor()
    assert m2.check(100.0, _ctx(work, present=False)) is None
    assert m2.check(100.0, _ctx(work, busy=True)) is None


def test_muted_keeps_only_safety_and_step_warning():
    work, m = WorkOrder(), ProactiveMonitor(muted=True)
    n = m.check(100.0, _ctx(work))
    assert n.kind == "safety"                                            # muted: no greeting, alert still
    work.execute("inspect", "blade_7")                                   # next step: remove (has a warning)
    n = m.check(110.0, _ctx(work))
    assert n.kind == "safety" and "Fan must be locked" in n.text
    assert m.check(120.0, _ctx(work)) is None                            # said once


def test_fault_finished_offers_next_and_focus_and_idle():
    work = WorkOrder()
    m = ProactiveMonitor(_alerted={"egt_2": 0.0}, realert_s=1e9)        # alert already given
    m._said.update({"welcome:guest", "warn:blade_7:1"})
    assert m.check(10.0, _ctx(work)) is None                             # first look: remembers what is done
    for cmd in ("inspect", "remove", "replace", "tighten", "complete"):
        work.execute(cmd, "blade_7")
    n = m.check(100.0, _ctx(work))
    assert n.kind == "progress" and n.suggestion == ("inspect", "bolt_4") and "Fan case bolt 4" in n.text
    n = m.check(130.0, _ctx(work, focus="egt_2", focus_s=3.0))
    assert n.kind == "focus" and n.suggestion == ("inspect", "egt_2")
    m.last_activity = 140.0
    assert m.check(170.0, _ctx(work)) is None                            # not idle long enough
    n = m.check(240.0, _ctx(work))
    assert n.kind == "idle" and "Inspect fan case bolt 4" in n.text


# ------------------------------------------------------------------ runtime integration
def test_runtime_suggestion_yes_runs_it_and_gesture_drops_it(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    rt.face_view = {"present": True}
    t = time.perf_counter()
    rt._proactive_step(t)                                                # greeting
    rt._proactive_step(t + 7)                                            # EGT alert + offer
    ev = drain(rt)
    assert [e["topic"] for e in kinds(ev, "assistant")] == ["welcome", "safety"]
    assert rt.pending is not None and rt.pending.kind == "suggest"
    rt.inject_speech(speech("yes", intent="confirm"))
    ev = run(rt, 0.3)
    act = kinds(ev, "action")[-1]
    assert act["command"] == "inspect" and act["target"] == "egt_2"
    # a new offer, then the user does a gesture instead: the offer goes away, the gesture is handled
    from canvas_app.server.runtime import Decision, Pending
    from canvas_app.fusion.types import Candidate
    now = time.perf_counter()
    rt.pending = Pending("suggest", Decision("confirm", "s", None, None, [], {}, {}, 0, 0, 0, 0, now),
                         [Candidate("inspect", "bolt_4")], now, now + 12)
    rt.inject_gesture(GestureInput("peace", 0.95, "right", time.perf_counter(), "model"))
    ev = run(rt, 1.2)
    assert any(e.get("state") == "dropped" for e in kinds(ev, "pending"))


def test_runtime_routes_questions_and_quiet(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    rt.inject_speech(speech("what is a turbofan", intent="question"))
    ev = run(rt, 0.5)
    answers = kinds(ev, "assistant")
    assert answers and answers[0]["state"] == "thinking" and not kinds(ev, "action")
    rt.inject_speech(speech("be quiet", intent="other"))
    ev = run(rt, 0.3)
    assert rt.proactive.muted and any("quiet" in e["text"] for e in kinds(ev, "assistant"))
    assert rt.snapshot()["assistant"]["proactive"] is False
