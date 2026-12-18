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
