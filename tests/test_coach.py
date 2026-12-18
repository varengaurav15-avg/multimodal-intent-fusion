"""Nova coaches a struggling user (assistant/proactive.py COACH), 13 Dec."""
import queue
import time

from canvas_app.assistant.proactive import COACH, COACH_EVERY_S, COACH_MAX, ProactiveContext, ProactiveMonitor
from tests.test_runtime import drain, kinds, make_rt, run, speech
from tests.test_wake_word import service


def ctx():
    return ProactiveContext({"faults": [], "sensors": {}}, {}, user_id="x", user_name="X")


def mon():
    m = ProactiveMonitor(name="Nova")
    m._said.add("welcome:x")                       # already greeted
    return m


def test_one_slip_is_not_struggling_two_are():
    m = mon()
    m.note_struggle("not_called", 100.0)
    assert m.check(101.0, ctx()) is None
    m.note_struggle("not_called", 110.0)
    n = m.check(111.0, ctx())
    assert n is not None and n.kind == COACH and "Hey Nova" in n.text


def test_tips_do_not_nag():
    m = mon()
    t = 1000.0
    said = 0
    for k in range(40):                             # struggling for a long time
        t += 30.0
        m.note_struggle("which_part", t)
        m.note_struggle("which_part", t + 1)
        n = m.check(t + 2, ctx())
        said += n is not None
    assert said == COACH_MAX
    m2 = mon()
    for t in (0.0, 1.0):
        m2.note_struggle("close_parts", t)
    assert m2.check(2.0, ctx()) is not None
    for t in (10.0, 11.0):
        m2.note_struggle("close_parts", t)
    assert m2.check(12.0, ctx()) is None            # within COACH_EVERY_S of the last tip
    for t in (COACH_EVERY_S + 20, COACH_EVERY_S + 21):
        m2.note_struggle("close_parts", t)
    assert m2.check(COACH_EVERY_S + 22, ctx()) is not None


def test_muted_assistant_gives_no_tips():
    m = mon()
    m.muted = True
    m.note_struggle("not_heard", 1.0)
    m.note_struggle("not_heard", 2.0)
    assert m.check(3.0, ctx()) is None


def test_asking_which_part_twice_brings_a_tip(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    rt.proactive._said.add("welcome:guest")
    rt.face_view = {"present": True}                         # someone at the screen
    rt.proactive._alerted["egt_2"] = time.perf_counter()     # the hot-probe alert was already given
    for _ in range(2):
        rt.inject_speech(speech("inspect", {"inspect": 0.95}, None, mode="none"))
        run(rt, 0.9)
        rt.pending = None
    ev = run(rt, 1.5)
    tips = [e for e in kinds(ev, "assistant") if e.get("topic") == COACH]
    assert tips and "ring fills" in tips[0]["text"]


def test_an_order_without_hey_nova_from_the_person_in_front_is_flagged():
    svc, box = service("inspect blade 7")
    svc.speaker_activity_fn = lambda a, b: 0.2                # lips moving
    from canvas_app.speech.audio import Utterance
    import numpy as np
    svc.process(Utterance(np.zeros(16000, np.float32), 10.0, 11.0, -30.0))
    asr = svc.transcripts.get_nowait()
    assert asr["dropped"] == "not called" and asr["missed_call"] is True
    box["text"] = "yeah we went there last week"               # room talk: not an order
    svc.process(Utterance(np.zeros(16000, np.float32), 20.0, 21.0, -30.0))
    assert svc.transcripts.get_nowait()["missed_call"] is False


def test_dropped_speech_events_are_not_held_back(tmp_path, monkeypatch):
    """12 Dec: asr events of dropped speech waited for the next accepted utterance (hours)."""
    rt = make_rt(tmp_path, monkeypatch)
    fake = type("S", (), {})()
    fake.results, fake.transcripts = queue.Queue(), queue.Queue()
    rt.speech = fake
    import threading
    th = threading.Thread(target=rt._speech_pump, daemon=True)
    th.start()
    fake.transcripts.put({"t": 1.0, "dropped": "not called", "missed_call": True})
    time.sleep(0.6)
    rt._stop.set()
    ev = []
    while not rt.events.empty():
        ev.append(rt.events.get_nowait())
    assert kinds(ev, "asr")
    assert rt._inputs.get_nowait() == ("struggle", {"kind": "not_called"})


def test_first_missed_call_shows_a_silent_hint_at_once(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    rt._handle("struggle", {"kind": "not_called"}, 100.0)
    toasts = [e["text"] for e in kinds(drain(rt), "toast")]
    assert toasts == ["Look at the screen when you speak, or start with “Hey Nova”."]
    rt._handle("struggle", {"kind": "not_called"}, 110.0)          # not again within 20 s
    assert kinds(drain(rt), "toast") == []
    rt._handle("struggle", {"kind": "which_part"}, 140.0)          # other difficulties: no toast here
    assert kinds(drain(rt), "toast") == []
