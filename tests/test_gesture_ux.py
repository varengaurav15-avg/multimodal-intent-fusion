"""Gesture UX (11 Dec): pinch is a tap, one action per gesture, a paused system says so."""
import time

from canvas_app.server.runtime import GestureInput, PointerSample, default_targets

from tests.test_runtime import kinds, make_rt, run


def cursor_on(rt, target_id, t0, seconds=0.3, pointing=False):
    tgt = next(t for t in default_targets() if t.id == target_id)
    for k in range(int(seconds / 0.033)):
        rt.inject_sample(PointerSample(t0 + k * 0.033, (tgt.x, tgt.y), pointing, None, 0.0, 0.0, True, True))


def test_pinch_taps_the_part_under_the_cursor_where_it_started(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    now = time.perf_counter()
    cursor_on(rt, "blade_7", now - 1.0, 0.4)            # pinch starts on blade 7 ...
    cursor_on(rt, "blade_9", now - 0.6, 0.6)            # ... and the drag ends on blade 9
    rt.inject_gesture(GestureInput("pinch_drag", 0.99, "right", now, "model", times=[now - 0.95, now]))
    ev = run(rt, 0.4)
    tap = kinds(ev, "tap")[-1]
    assert tap["part"] == "blade_7" and tap["name"] == "Fan blade 7"
    assert rt.lock.part == "blade_7"                    # follow-up gestures act on it
    assert not kinds(ev, "decision") and not rt.work.exploded      # no longer "exploded view"
    assert kinds(ev, "gesture")[-1]["command"] == "tap"
    rt.ui_command("inspect", "blade_7", how="pinch")    # what the UI sends back for that tap
    act = kinds(run(rt, 0.2), "action")[-1]
    assert act["command"] == "inspect" and act["how"] == "pinch" and rt.work.selected == "blade_7"


def test_pinch_on_nothing_uses_the_locked_part(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    rt.lock.set("bolt_4", 0.0)
    now = time.perf_counter()
    rt.inject_gesture(GestureInput("pinch_drag", 0.99, "right", now, "model", times=[now - 0.5, now]))
    assert kinds(run(rt, 0.3), "tap")[-1]["part"] == "bolt_4"


def test_one_action_per_gesture_across_both_hands(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    rt.lock.set("blade_7", 0.0)
    now = time.perf_counter()
    rt.inject_gesture(GestureInput("loop", 0.99, "left", now, "model"))
    rt.inject_gesture(GestureInput("swipe_down", 0.99, "right", now + 0.3, "model"))   # hand coming back
    ev = run(rt)
    decs = kinds(ev, "decision")
    assert len(decs) == 1 and decs[0]["best"]["command"] == "inspect", decs
    assert [g.get("ignored") for g in kinds(ev, "gesture")] == [None, "cooldown"]
    rt.inject_gesture(GestureInput("thumbs_up", 0.9, "right", time.perf_counter(), "canned"))
    assert kinds(run(rt, 0.2), "gesture")[-1].get("ignored") is None      # yes/no never cools down


def test_wave_never_switches_off_and_paused_system_says_so(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    assert rt.toggle.on
    import numpy as np
    rt.inject_gesture(GestureInput("wave", 0.95, "right", time.perf_counter(), "wave", wrist=[np.array([0.0, 0.3])]))
    run(rt, 0.2)
    assert rt.toggle.on
    rt.set_toggle(False)
    rt.lock.set("blade_7", 0.0)
    rt.inject_gesture(GestureInput("loop", 0.99, "right", time.perf_counter(), "model"))
    ev = run(rt)
    assert kinds(ev, "decision")[-1]["reason"] == "system is off"
    assert any("paused" in t["text"] for t in kinds(ev, "toast"))


def test_loop_acts_on_the_part_locked_when_it_started(tmp_path, monkeypatch):
    """12 Dec: drawing the loop (index finger out) moved the cursor onto a neighbour, which took over
    the lock, and the loop inspected the wrong part."""
    rt = make_rt(tmp_path, monkeypatch)
    now = time.perf_counter()
    cursor_on(rt, "blade_7", now - 2.0, 1.3, pointing=True)      # point and hold: blade 7 locks
    assert rt.lock.part == "blade_7"
    cursor_on(rt, "blade_9", now - 0.7, 0.7, pointing=True)      # the loop's motion drifts onto blade 9
    rt.inject_gesture(GestureInput("loop", 0.98, "right", now, "model", times=[now - 1.0, now]))
    ev = run(rt)
    dec = kinds(ev, "decision")[-1]
    assert dec["best"]["command"] == "inspect" and dec["best"]["target"] == "blade_7", dec["best"]
    assert rt.lock.part == "blade_7"                              # lock put back


def test_wave_while_on_is_not_shown_as_a_gesture(tmp_path, monkeypatch):
    import numpy as np
    rt = make_rt(tmp_path, monkeypatch)
    assert rt.toggle.on
    rt.inject_gesture(GestureInput("wave", 0.9, "right", time.perf_counter(), "wave", wrist=[np.array([0.5, 0.3])]))
    assert kinds(run(rt, 0.2), "gesture")[-1]["ignored"] == "already on"


def test_sure_fast_swipe_is_not_taken_for_reaching():
    from canvas_app.gating.gates import IntentGate
    gate = IntentGate(model_path=tmp_missing())
    base = {"in_region": 1, "face_present": 1, "yaw_abs": 0, "pitch_abs": 10, "speech_cmd": 0, "asr_conf": 0}
    assert gate(base | {"gesture_conf": 0.98, "speed_max": 15.3}).value == 1
    assert gate(base | {"gesture_conf": 0.7, "speed_max": 15.3}).value == 0
    assert gate(base | {"gesture_conf": 0.98, "speed_max": 40.0}).value == 0


def tmp_missing():
    from pathlib import Path
    return Path("does/not/exist.onnx")


def test_assistant_facts_say_which_steps_are_done():
    from canvas_app.maintenance.scenario import WorkOrder
    w = WorkOrder()
    for c in ("inspect", "remove", "replace", "tighten"):
        assert w.execute(c, "blade_7")[0]
    text = w.context_text()
    assert "Steps already DONE: Inspect fan blade 7" in text and "Remove fan blade 7" in text
    assert "now at step 5/5: Sign off the repair" in text and "Part status: replaced" in text
