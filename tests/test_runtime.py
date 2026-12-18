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
    # the rule gate, not whatever intent model is trained on this laptop (13 Dec: a newly trained
    # gate made 5 tests depend on the model file); the learned gate has its own tests
    from canvas_app.gating.gates import IntentGate
    rt.intent = IntentGate(model_path=tmp_path / "no_intent_model.onnx")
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


def speech(text, cmd=None, tgt=None, mode="named", intent="command", choice=None, deictic=None,
           asr_conf=0.95, understanding_conf=0.95, keyword_backed=True, source="test"):
    return SpeechInterpretation(text=text, intent=intent, command_probs=cmd, target_probs=tgt,
                                target_mode=mode, choice=choice, deictic_time=deictic,
                                asr_conf=asr_conf, understanding_conf=understanding_conf, source=source,
                                keyword_backed=keyword_backed)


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


def test_guest_fist_is_refused_silently(tmp_path, monkeypatch):
    # a stranger's relaxed hand often reads as a fist (= reset): no warning, no face check, nothing reset
    rt = make_rt(tmp_path, monkeypatch)
    rt.user = Profile("varun", "Varun", "technician")      # enrolled but not verified this session
    rt.inject_gesture(GestureInput("fist", 0.99, "right", time.perf_counter(), "model"))
    ev = run(rt)
    assert kinds(ev, "decision")[-1]["reason"] == "operator verification required"
    assert not kinds(ev, "toast")
    assert rt.liveness is None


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


def test_every_step_lists_known_tools():
    from canvas_app.maintenance.scenario import TOOL_IDS, WorkOrder, catalog
    w = WorkOrder()
    assert {t["id"] for t in catalog()["tools"]} == TOOL_IDS
    for f in w.faults:
        assert f.task_card
        for step in f.procedure:
            assert set(step["tools"]) <= TOOL_IDS


def test_wake_word_switches_on_and_opens_a_request(tmp_path, monkeypatch):
    from canvas_app.speech.live import only_wake_phrase, wake_word_in
    assert wake_word_in("hey nova inspect") and wake_word_in("nova") and wake_word_in("okay nova")
    assert not wake_word_in("i know what you mean") and not wake_word_in("tell the team nova is great")
    assert only_wake_phrase("Hey Nova!") and not only_wake_phrase("hey nova next step")
    rt = make_rt(tmp_path, monkeypatch)
    rt.set_toggle(False)
    drain(rt)
    rt.inject_speech(speech("Hey Nova", intent="other"))           # system off: the call wakes it
    ev = run(rt, 0.3)
    assert kinds(ev, "wake") and rt.toggle.on
    assert [e for e in kinds(ev, "toggle") if e["on"] and e["source"] == "voice"]
    assert not kinds(ev, "assistant") and rt.snapshot()["speech"]["awake"]
    rt.inject_speech(speech("tell me a joke", intent="other"))     # small talk right after the call
    ev = run(rt, 0.3)
    assert kinds(ev, "assistant") and not rt.snapshot()["speech"]["awake"]


def test_live_wake_event_then_command_executes(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    rt.set_toggle(False)
    rt._inputs.put(("wake", {"text": "hey nova", "source": "voice"}))    # from the live captions
    run(rt, 0.1)
    assert rt.toggle.on
    rt.inject_speech(speech("hey nova inspect fan blade seven", {"inspect": 0.95}, {"blade_7": 0.97}))
    ev = run(rt)
    assert kinds(ev, "action") and kinds(ev, "action")[-1]["command"] == "inspect"
    assert not kinds(ev, "wake")                                    # one wake per call


def test_messages_to_the_browser_are_strict_json():
    # a NaN (hand speed of a voice-only command) made JSON.parse drop whole decision events
    import json
    from canvas_app.server.app import dumps
    out = json.loads(dumps({"intent": {"speed_mean": float("nan"), "ok": 1.5}, "v": [float("inf"), np.float32(2)]}))
    assert out == {"intent": {"speed_mean": None, "ok": 1.5}, "v": [None, 2.0]}


def test_wake_word_mode_small_talk_needs_the_name_even_facing_the_screen(tmp_path, monkeypatch):
    """17 Dec: "I should still have it somewhere here", said facing the screen while Nova's offer was open,
    reached the agent and it opened a part."""
    rt = make_rt(tmp_path, monkeypatch)
    rt.mode = "demo"
    asked = []
    rt.assistant.ask = lambda text, user, **kw: asked.append(text)
    rt._addressed = lambda text, now: True                      # facing the screen, system on
    rt._on_speech(speech("I should still have it somewhere here", intent="other", source="llm"), 100.0)
    assert asked == []
    rt._on_speech(speech("Hey Nova how is your day", intent="other", source="llm"), 101.0)
    assert asked == ["Hey Nova how is your day"]


def test_weather_here_never_holds_the_answer_and_follows_up_when_allowed(tmp_path, monkeypatch):
    import canvas_app.assistant.free_cloud as fc
    monkeypatch.setattr(fc, "user_env", lambda name: "")
    rt = make_rt(tmp_path, monkeypatch)
    rt.LOCATION_WAIT_S = 0.05
    asked = []
    rt.assistant.ask = lambda text, user, **kw: asked.append(text)

    class Web:
        def weather_at(self, lat, lon, label="your location"):
            return f"weather at {lat},{lon}"

    out = rt._weather_here(Web())
    assert out.startswith("Done: asked for the location") and "tell you their city" in out
    rt.set_location(12.97, 77.59)                               # the user clicked Allow afterwards
    assert asked == ["What's the weather here right now?"]
    assert rt._weather_here(Web()) == "weather at 12.97,77.59"

