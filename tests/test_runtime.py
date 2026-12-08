"""Headless runtime tests: no camera, no microphone. Inputs are injected, time is stepped."""
import time

import numpy as np
import pytest

from canvas_app.core.profiles import Profile
from canvas_app.server.runtime import GestureInput, PointerSample, Runtime, RuntimeOptions, default_targets
from canvas_app.speech.understanding import SpeechInterpretation


def make_rt(tmp_path, monkeypatch):
    import canvas_app.core.profiles as profiles
    monkeypatch.setattr(profiles, "PROFILE_DIR", tmp_path / "profiles")
    rt = Runtime(RuntimeOptions(camera=False, speech=False, log=False))
    return rt


def drain(rt):
    out = []
    while not rt.events.empty():
        out.append(rt.events.get_nowait())
    return out


def run(rt, seconds=1.5):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        rt.tick(time.perf_counter())
        time.sleep(0.01)
    return drain(rt)


def speech(text, cmd=None, tgt=None, mode="named", intent="command", choice=None, deictic=None):
    return SpeechInterpretation(text=text, intent=intent, command_probs=cmd, target_probs=tgt,
                                target_mode=mode, choice=choice, deictic_time=deictic,
                                asr_conf=0.95, understanding_conf=0.95, source="test")


def point_at(rt, target_id, jitter=(0.0, 0.0)):
    tgt = next(t for t in default_targets() if t.id == target_id)
    now = time.perf_counter()
    for k in range(15):
        rt.inject_sample(PointerSample(now - 0.5 + k * 0.033, (tgt.x + jitter[0], tgt.y + jitter[1]), True,
                                       None, 0.0, 0.0, True, True))


def kinds(events, type_):
    return [e for e in events if e["type"] == type_]


def test_voice_named_command_executes(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    rt.inject_speech(speech("inspect fan blade seven", {"inspect": 0.95}, {"blade_7": 0.97}))
    ev = run(rt)
    dec = kinds(ev, "decision")[-1]
    assert dec["kind"] == "execute", dec
    assert dec["best"]["target"] == "blade_7"
    act = kinds(ev, "action")[-1]
    assert act["ok"] and act["command"] == "inspect"
    assert rt.work.selected == "blade_7"


def test_gesture_only_remove_needs_confirm_then_thumbs_up(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    point_at(rt, "egt_2")
    rt.inject_gesture(GestureInput("swipe_down", 0.97, "right", time.perf_counter(), "model"))
    ev = run(rt)
    dec = kinds(ev, "decision")[-1]
    assert dec["kind"] == "confirm", dec
    assert rt.pending is not None and rt.pending.options[0].target == "egt_2"
    rt.inject_gesture(GestureInput("thumbs_up", 0.9, "right", time.perf_counter(), "canned"))
    ev = run(rt, 0.3)
    assert kinds(ev, "action")[-1]["command"] == "remove"
    assert rt.work.status["egt_2"] == "removed"


def test_guest_cannot_sign_off(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    rt.inject_speech(speech("sign off the repair", {"complete": 0.95}, None, mode="none"))
    ev = run(rt)
    assert kinds(ev, "decision")[-1]["reason"] == "operator verification required"
    assert any("verified technician" in t["text"] for t in kinds(ev, "toast"))
    assert not rt.work.signoffs


def test_verified_technician_sign_off_after_steps(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    rt.user, rt.user_live = Profile("varun", "Varun", "technician"), True
    for cmd in ("inspect", "remove", "replace", "tighten"):
        rt.ui_command(cmd, "blade_7")
    run(rt, 0.2)
    rt.inject_speech(speech("sign off", {"complete": 0.95}, None, mode="none"))
    ev = run(rt)
    assert kinds(ev, "decision")[-1]["kind"] == "confirm"           # destructive: always confirm
    rt.inject_speech(speech("yes", intent="confirm"))
    ev = run(rt, 0.3)
    assert rt.work.signoffs and rt.work.signoffs[0]["user"] == "Varun"


def test_ambiguous_pointing_clarifies_then_choice(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    a = next(t for t in default_targets() if t.id == "blade_1")
    b = next(t for t in default_targets() if t.id == "blade_2")
    mid = ((a.x + b.x) / 2 - a.x, (a.y + b.y) / 2 - a.y)
    point_at(rt, "blade_1", jitter=mid)
    rt.inject_speech(speech("mark this", {"mark": 0.95}, None, mode="pointed", deictic=time.perf_counter() - 0.2))
    ev = run(rt)
    dec = kinds(ev, "decision")[-1]
    assert dec["kind"] == "clarify", dec
    assert {o.target for o in rt.pending.options} == {"blade_1", "blade_2"}
    first = rt.pending.options[0].target
    rt.inject_speech(speech("the first one", intent="choice", choice=1))
    ev = run(rt, 0.3)
    act = kinds(ev, "action")[-1]
    assert act["command"] == "mark" and act["target"] == first


def test_question_gets_answer_not_action(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    rt.inject_speech(speech("what's the next step", intent="question"))
    ev = run(rt, 0.3)
    assert kinds(ev, "assistant") and not kinds(ev, "action")


def test_toggle_off_ignores_everything(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    rt.set_toggle(False)
    rt.inject_speech(speech("inspect blade seven", {"inspect": 0.95}, {"blade_7": 0.97}))
    ev = run(rt)
    assert kinds(ev, "decision")[-1]["reason"] == "system is off"
    assert not kinds(ev, "action")


def test_speech_and_gesture_fuse_into_one_episode(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    point_at(rt, "bolt_4")
    now = time.perf_counter()
    rt.inject_gesture(GestureInput("peace", 0.9, "right", now, "model"))
    rt.inject_speech(speech("flag this", {"mark": 0.9}, None, mode="pointed", deictic=now))
    ev = run(rt)
    decs = kinds(ev, "decision")
    assert len(decs) == 1, decs
    assert decs[0]["kind"] == "execute" and decs[0]["best"]["target"] == "bolt_4"
    assert set(decs[0]["weights"]) >= {"voice", "gesture"}


def test_ask_target_when_command_has_no_part(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    rt.inject_speech(speech("remove it", {"remove": 0.95}, None, mode="none"))
    ev = run(rt)
    assert rt.pending is not None and rt.pending.kind == "ask_target"
    rt.inject_speech(speech("fan blade seven", intent="other", tgt={"blade_7": 0.95}))
    ev = run(rt, 0.3)
    act = kinds(ev, "action")[-1]
    assert act["command"] == "remove" and act["target"] == "blade_7"


def test_snapshot_is_json_safe(tmp_path, monkeypatch):
    import json
    rt = make_rt(tmp_path, monkeypatch)
    json.dumps(rt.snapshot())
    json.dumps(rt.work.state())
