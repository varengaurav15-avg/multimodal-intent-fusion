"""Fixes from the 18 Dec 18:37 live session (Varun: "gaze is backfiring", "still some ambiguity")."""
import math
from types import SimpleNamespace

import numpy as np

from canvas_app.gating.gates import motion_features
from tests.test_runtime import drain, kinds, make_rt


def test_lost_hand_frames_no_longer_make_the_speed_nan():
    t = [0.0, 0.1, 0.2, 0.3, 0.4]
    w = [np.array([0.5, 0.5]), np.array([np.nan, np.nan]), np.array([0.52, 0.5]), np.array([0.54, 0.5]),
         np.array([0.56, 0.5])]
    f = motion_features(t, w, 0.1)
    assert all(math.isfinite(v) for v in f.values()) and f["speed_mean"] > 0


def test_learned_gate_falls_back_to_the_rules_on_a_missing_feature():
    from canvas_app.gating.gates import IntentGate
    gate = IntentGate()

    class Boom:
        def run(self, *a, **k):
            raise AssertionError("the model must not see NaN features")

    gate.session, gate.threshold = Boom(), 0.5
    f = {"gesture_conf": 0.95, "in_region": 1.0, "face_present": 1.0, "yaw_abs": 0.0, "pitch_abs": 0.0,
         "speech_cmd": 0.0, "asr_conf": 0.0, "duration_s": 0.9, "speed_mean": float("nan"),
         "speed_max": float("nan"), "accel_max": float("nan")}
    r = gate(f)
    assert r.value == 1.0 and "deliberate" in r.reason            # 18 Dec: six real loops / swipes rejected


def test_naming_the_part_answers_which_part_without_the_llm():
    from canvas_app.speech.understanding import SpeechUnderstanding
    from tests.test_speech_understanding import CMDS, TGTS, CountingLLM, tr
    llm = CountingLLM()
    und = SpeechUnderstanding(CMDS, llm)
    t = TGTS[0]
    out = und.interpret(tr(t.name + "."), TGTS, pending_question=True)
    assert out.target_probs == {t.id: 1.0} and llm.calls == 0 and out.source == "keywords-fast"


def test_gaze_only_counts_after_a_calibration_that_passed(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    assert not rt.gaze_trusted()
    rt.gaze_model = SimpleNamespace(check_error=0.41, sigma_x=0.05, sigma_y=0.05)     # "poor" (18 Dec)
    assert not rt.gaze_trusted()
    rt.gaze_model.check_error = 0.07
    assert rt.gaze_trusted()
    from canvas_app.fusion.engine import EngineConfig
    assert EngineConfig().base_weights["gaze"] < EngineConfig().base_weights["gesture"]


def test_face_check_gives_each_step_its_own_time_and_a_looser_turn():
    from canvas_app.security.face_id import LivenessChallenge
    lv = LivenessChallenge(["blink", "turn"], 0.0)
    lv.update(1.0, {"eyeBlinkLeft": 0.5, "eyeBlinkRight": 0.5}, 0.0, True)
    lv.update(7.5, {"eyeBlinkLeft": 0.1, "eyeBlinkRight": 0.1}, 0.0, True)     # blink took 7.5 s
    assert lv.index == 1 and not lv.failed
    lv.update(8.0, {}, 0.0, True)
    lv.update(10.0, {}, 13.0, True)                                            # turned 13 deg
    lv.update(13.0, {}, 8.0, True)                                             # back to within 9 deg
    assert lv.passed                                                           # 13 s in all: was a timeout


def test_nova_can_start_the_face_check_and_never_for_a_guest(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    assert rt._tool("verify_identity", {}, "how do I become verified").startswith("Failed")     # guest
    rt.user = SimpleNamespace(id="gaurav", name="Gaurav", role="operator")
    rt.user_live = False
    rt.opts.face_id = True
    out = rt._tool("verify_identity", {}, "how do I become verified")
    assert out.startswith("Done") and rt.liveness is not None
    assert kinds(drain(rt), "liveness")[-1]["state"] == "started"
    from canvas_app.assistant.chat import SYSTEM_PROMPT
    assert "no other pages" in SYSTEM_PROMPT and "verify_identity" in SYSTEM_PROMPT


def test_called_plain_command_takes_the_fast_path_even_when_whisper_is_unsure():
    from canvas_app.speech.understanding import SpeechUnderstanding
    from tests.test_speech_understanding import CMDS, TGTS, CountingLLM, tr
    llm = CountingLLM()
    und = SpeechUnderstanding(CMDS, llm)
    t = TGTS[0]
    called = tr(f"hey nova remove {t.name}")
    called.confidence = 0.24                                   # 19 Dec: sent to the agent, 21 s, nothing done
    out = und.interpret(called, TGTS, agent=True)
    assert out.source == "keywords-fast" and out.command_probs == {"remove": 1.0} and llm.calls == 0
    plain = tr(f"remove {t.name}")
    plain.confidence = 0.24                                    # not called: unsure words still go the slow way
    assert und.interpret(plain, TGTS).source != "keywords-fast"


def test_job_requests_try_the_local_model_first_and_fall_back_to_the_cloud():
    from canvas_app.assistant.cloud import BrainLLM

    class Brain:
        ready = True

        def __init__(self, name, fail=False):
            self.name, self.fail, self.calls = name, fail, 0

        def stream_tools(self, messages, tools, **kw):
            self.calls += 1
            if self.fail:
                raise RuntimeError("down")
            yield ("text", self.name)

        def mark_down(self, why):
            pass

    cloud, local = Brain("cloud"), Brain("local")
    b = BrainLLM(cloud, lambda: local)
    assert [x[1] for x in b.stream_tools([], [], prefer_local=True)] == ["local"] and cloud.calls == 0
    assert [x[1] for x in b.stream_tools([], [])] == ["cloud"]                     # general: cloud first
    local.fail = True
    assert [x[1] for x in b.stream_tools([], [], prefer_local=True)] == ["cloud"]  # local down: the cloud


def test_weather_is_kept_fresh_for_the_users_places(tmp_path, monkeypatch):
    import canvas_app.assistant.free_cloud as fc
    monkeypatch.setattr(fc, "user_env", lambda name: "Pune" if name == "NOVA_CITY" else "")
    rt = make_rt(tmp_path, monkeypatch)
    rt.memory.remember(rt.user.id, "Lives in Bengaluru")
    rt._location = (12.97, 77.59, __import__("time").perf_counter())
    places = rt.weather_places()
    assert places[0] == ("", 12.97, 77.59) and ("Bengaluru", None, None) in places and ("Pune", None, None) in places
    from canvas_app.assistant.web import WebTools
    calls = []

    class Http:
        def get(self, url, params=None, **kw):
            calls.append(url)
            data = ({"results": [{"name": "Pune", "latitude": 18.5, "longitude": 73.9}]} if "geocoding" in url
                    else {"current": {"temperature_2m": 30}, "daily": {}})
            return SimpleNamespace(status_code=200, json=lambda: data)

    w = WebTools(http=Http(), key="")
    w.weather_data("Pune")
    n = len(calls)
    w.weather_data("Pune")
    assert len(calls) == n                                     # cached
    w.weather_data("Pune", fresh=True)
    assert len(calls) == n + 1                                 # a refresh skips the cache (place stays known)


def test_a_black_camera_picture_shows_on_the_start_screen(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    rt.preflight["camera"] = {"status": "ok", "detail": "640x480"}
    black = np.zeros((480, 640, 3), np.uint8)
    for i in range(10):
        rt._check_dark(black, 100.0 + i * 0.5)
    assert rt.preflight["camera"]["status"] == "warn" and "black" in rt.preflight["camera"]["detail"]
    rt._check_dark(np.full((480, 640, 3), 120, np.uint8), 106.0)
    assert rt.preflight["camera"] == {"status": "ok", "detail": "640x480"}
