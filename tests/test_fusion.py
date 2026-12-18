"""Stage 1 + Stage 2 tests, including the worked example from the project summary."""
import pytest

from canvas_app.fusion.engine import EngineConfig, ScoringEngine, compute_friction
from canvas_app.fusion.evidence import gaze_evidence, gesture_evidence, point_to_target_probs, speech_quality, voice_evidence
from canvas_app.fusion.types import CommandSpec, ModalityEvidence, Target
from canvas_app.gating.gates import EngagementToggle, IntentGate

CMDS = [CommandSpec("delete", confirm_if_gesture_only=True), CommandSpec("move"),
        CommandSpec("undo", needs_target=False), CommandSpec("clear", needs_target=False, destructive=True)]
TARGETS = [Target("circle", "circle", 0.45, 0.5, 0.04), Target("square", "square", 0.55, 0.5, 0.04)]


def ev(name, cmd=None, tgt=None, q=1.0):
    return ModalityEvidence(name, cmd, tgt, q, True)


def engine(**kw):
    cfg = EngineConfig(**kw)
    return ScoringEngine(CMDS, cfg)


def test_worked_example_quiet_room():
    # Summary 6.4: voice 0.8/0.2, gesture 0.4/0.6, gaze 0.7/0.3, weights 0.5/0.3/0.2, F=0.1 both.
    e = engine(lam=0.10, friction_mode="margin", margin_mu=0.0,    # friction equal -> ignore for ranking
               base_weights={"voice": .5, "gesture": .3, "gaze": .2})  # the synopsis' weights (gaze is 0.1 since 19 Dec)
    evid = {"voice": ev("voice", {"delete": 1}, {"circle": .8, "square": .2}),
            "gesture": ev("gesture", None, {"circle": .4, "square": .6}),
            "gaze": ev("gaze", None, {"circle": .7, "square": .3})}
    d = e.decide(evid, TARGETS)
    assert d.best.candidate.target == "circle"
    assert d.best.score == pytest.approx(0.66, abs=1e-6)       # 0.4+0.12+0.14 (before the shared -0.1)
    assert d.runner_up.score == pytest.approx(0.34, abs=1e-6)
    assert d.kind == "execute"


def test_worked_example_noisy_room_asks():
    e = engine(base_weights={"voice": .2, "gesture": .5, "gaze": .3}, friction_mode="margin", margin_mu=0.0)
    evid = {"voice": ev("voice", {"delete": 1}, {"circle": .5, "square": .5}),
            "gesture": ev("gesture", None, {"circle": .4, "square": .6}),
            "gaze": ev("gaze", None, {"circle": .7, "square": .3})}
    d = e.decide(evid, TARGETS)
    assert d.lead == pytest.approx(0.02, abs=1e-6) and d.kind == "clarify"


def test_gates_block_everything():
    e = engine()
    evid = {"voice": ev("voice", {"delete": 1}, {"circle": 1})}
    assert e.decide(evid, TARGETS, g_toggle=0).kind == "ignore"
    assert e.decide(evid, TARGETS, i_intent=0).kind == "ignore"


def test_destructive_needs_confirmation_and_global_commands():
    e = engine()
    d = e.decide({"voice": ev("voice", {"clear": 1})}, TARGETS)
    assert d.kind == "confirm" and d.best.candidate.target is None
    d = e.decide({"voice": ev("voice", {"undo": 1})}, TARGETS)
    assert d.kind == "execute"


def test_gesture_only_delete_needs_confirm_but_spoken_does_not():
    e = engine()
    g = gesture_evidence("swipe_down", 0.95, {"swipe_down": "delete"}, (0.45, 0.5), 0.02, 1.0, TARGETS)
    assert e.decide({"gesture": g}, TARGETS).kind == "confirm"
    v = ev("voice", {"delete": 1}, {"circle": 1})
    assert e.decide({"gesture": g, "voice": v}, TARGETS).kind == "execute"


def test_command_without_target_asks_which_part():
    e = engine()
    d = e.decide({"voice": ev("voice", {"delete": 1}, None)}, TARGETS)
    assert d.kind == "clarify" and d.extra.get("ask") == "target"


def test_named_part_counts_even_when_hidden_in_the_view():
    # The 3-D view reports "square" as occluded (selectable=False). Saying its name must still work;
    # pointing at the hidden spot must not select it.
    hidden = [TARGETS[0], Target("square", "square", 0.55, 0.5, 0.04, selectable=False)]
    e = engine()
    d = e.decide({"voice": ev("voice", {"delete": 1}, {"square": 1.0})}, hidden)
    assert d.kind == "execute" and d.best.candidate.target == "square"
    assert point_to_target_probs((0.55, 0.5), 0.02, hidden) == {"circle": 1.0}


def test_many_parts_do_not_dilute_the_margin():
    # 60 parts on screen; speech says "delete this", hand clearly on part 30.
    parts = [Target(f"p{i}", f"part {i}", (i % 10) / 10 + 0.05, (i // 10) / 6 + 0.05, 0.02) for i in range(60)]
    e = engine()
    tp = point_to_target_probs((parts[30].x, parts[30].y), 0.01, parts)
    d = e.decide({"voice": ev("voice", {"delete": 1}, None), "gesture": ev("gesture", None, tp)}, parts)
    assert d.best.candidate.target == "p30" and d.kind == "execute"


def test_friction_crowded_vs_isolated():
    ts = [Target("a", "a", .1, .1, .03), Target("b", "b", .5, .5, .03), Target("c", "c", .52, .5, .03)]
    f = compute_friction(ts)
    assert f["a"] < 0.01 and f["b"] > 0.5 and f["c"] > 0.5


def test_quality_lowers_weight():
    e = engine()
    d = e.decide({"voice": ev("voice", {"delete": 1}, {"circle": 1}, q=0.1),
                  "gesture": ev("gesture", None, {"square": 1}, q=1.0)}, TARGETS)
    assert d.weights["gesture"] > d.weights["voice"]


def test_speech_quality_drops_in_noise():
    assert speech_quality(25, .9, .9) > speech_quality(3, .9, .9)


def test_gaze_without_face_is_absent():
    g = gaze_evidence(None, (.05, .05), TARGETS)
    assert not g.present and g.quality == 0


def test_toggle_cooldown_and_position():
    t = EngagementToggle(start_on=False)
    assert t.on_wave(1.0, 0.3, True, 0.9) and t.on
    assert not t.on_wave(1.5, 0.3, True, 0.9)          # cooldown
    assert not t.on_wave(5.0, 0.9, True, 0.9)          # hand low (not near face)
    assert not t.on_wave(5.0, 0.3, True, 0.9) and t.on    # a wave never switches it off (11 Dec)
    t.set(False, 6.0)
    assert not t.on_wave(6.5, 0.3, True, 0.9)          # cooldown after the UI switch too
    assert t.on_wave(8.0, 0.3, True, 0.9) and t.on


def test_intent_rule():
    g = IntentGate(model_path="/nonexistent.onnx")
    assert g.mode == "rule"
    ok = g({"gesture_conf": .9, "in_region": 1, "face_present": 1, "yaw_abs": 5, "pitch_abs": 5, "speed_max": 3})
    assert ok.value == 1
    away = g({"gesture_conf": .9, "in_region": 1, "face_present": 1, "yaw_abs": 70, "pitch_abs": 5, "speed_max": 3})
    assert away.value == 0
    reach = g({"gesture_conf": .9, "in_region": 1, "face_present": 1, "yaw_abs": 5, "speed_max": 30})
    assert reach.value == 0
    spoken = g({"speech_cmd": 1, "face_present": 1, "yaw_abs": 5, "pitch_abs": 5, "asr_conf": .7})
    assert spoken.value == 1


def test_voice_and_pointing_disagree_clarifies():
    e = engine()
    evid = {"voice": ev("voice", {"move": 1}, {"circle": .95, "square": .05}),
            "gesture": ev("gesture", None, {"circle": .05, "square": .95})}
    d = e.decide(evid, TARGETS)
    assert d.kind == "clarify" and d.reason == "inputs disagree"
    assert {d.best.candidate.target, d.runner_up.candidate.target} == {"circle", "square"}


def test_silent_modality_does_not_dilute():
    # "move this" + pointing: voice has no target opinion, so it must not pull the score down.
    e = engine()
    evid = {"voice": ev("voice", {"move": 1}, None), "gesture": ev("gesture", None, {"circle": .9, "square": .1})}
    d = e.decide(evid, TARGETS)
    assert d.kind == "execute" and d.best.candidate.target == "circle"
    assert d.best.p["voice"] == pytest.approx(d.best.p["gesture"], abs=1e-6)   # defers to the pointer


# ---------------------------------------------------------------- new equation (10 Dec spec)
TIER_CMDS = [CommandSpec("mark"), CommandSpec("remove", confirm_if_gesture_only=True),
             CommandSpec("inspect")]
APART = [Target("a", "a", 0.2, 0.5, 0.03), Target("b", "b", 0.8, 0.5, 0.03)]     # far apart: F ~ 0


def test_risk_tiers_need_a_clearer_win_for_high_risk_commands():
    e = ScoringEngine(TIER_CMDS, EngineConfig())
    split = {"a": 0.56, "b": 0.44}                       # lead 0.12: enough for SAFE (0.08), not HIGH (0.15)
    d = e.decide({"voice": ev("voice", {"mark": 1.0}, split)}, APART)
    assert d.kind == "execute" and d.lam == 0.06 and d.extra["tier"] == "safe"
    d = e.decide({"voice": ev("voice", {"remove": 1.0}, split)}, APART)
    assert d.kind == "clarify" and d.reason == "top two too close" and d.lam == 0.12
    assert d.extra["tier"] == "high" and d.extra["min_score"] == 0.32
    # unknown command (generic sets): old single values
    assert EngineConfig().tier("delete") == ("default", 0.10, 0.20, 0.10)


def test_lambda_is_per_command():
    crowd = [Target("a", "a", 0.50, 0.5, 0.03), Target("b", "b", 0.56, 0.5, 0.03)]
    e = ScoringEngine(TIER_CMDS, EngineConfig())
    f = compute_friction(crowd)["a"]
    d1 = e.decide({"voice": ev("voice", {"mark": 1.0}, {"a": 1.0})}, crowd)
    d2 = e.decide({"voice": ev("voice", {"remove": 1.0}, {"a": 1.0})}, crowd)
    assert d1.best.score == pytest.approx(1.0 - 0.06 * f, abs=1e-6)
    assert d2.best.score == pytest.approx(1.0 - 0.12 * f, abs=1e-6)


def test_signal_gate_asks_to_repeat():
    e = ScoringEngine(TIER_CMDS, EngineConfig())
    d = e.decide({"voice": ev("voice", {"mark": 1.0}, {"a": 1.0}, q=0.4)}, APART)   # u = 0.45 * 0.4 = 0.18
    assert d.kind == "ignore" and d.reason == "signal too weak" and d.extra["ask"] == "repeat"
    assert d.extra["signal"] == pytest.approx(0.18)
    d = e.decide({"voice": ev("voice", {"mark": 1.0}, {"a": 1.0}, q=0.6)}, APART)   # u = 0.27
    assert d.kind == "execute"


def test_inputs_out_of_step_in_time_count_less():
    from canvas_app.fusion.engine import time_factor
    assert time_factor(0.0, 0.8, 0.8) == pytest.approx(0.6065, abs=1e-4)          # one sigma_t away
    assert time_factor(None, 3.0, 0.8) == 1.0                                      # unknown time: no penalty
    e = ScoringEngine(TIER_CMDS, EngineConfig())
    voice = ModalityEvidence("voice", {"mark": 1.0}, None, 1.0, True, t=0.0)        # "mark this" at t_ref
    ptr_now = ModalityEvidence("gesture", None, {"a": 1.0}, 1.0, True, t=0.0)
    ptr_late = ModalityEvidence("gesture", None, {"a": 1.0}, 1.0, True, t=1.6)
    d_now = e.decide({"voice": voice, "gesture": ptr_now}, APART, t_ref=0.0)
    d_late = e.decide({"voice": voice, "gesture": ptr_late}, APART, t_ref=0.0)
    assert d_now.weights["gesture"] == pytest.approx(0.5)                          # voice and gesture equal
    assert d_late.weights["gesture"] < d_now.weights["gesture"]
    assert d_late.extra["time_factor"]["gesture"] == pytest.approx(0.1353, abs=1e-3)   # exp(-2)
    # a gesture alone, long after the moment referred to, is not enough to act on
    late_alone = ModalityEvidence("gesture", {"mark": 1.0}, {"a": 1.0}, 1.0, True, t=2.0)
    assert e.decide({"gesture": late_alone}, APART, t_ref=0.0).reason == "signal too weak"


def test_demo_policy_lets_the_equation_settle_a_safe_conflict_but_risky_ones_ask():
    from canvas_app.fusion.engine import DEMO_CONFLICT_ASK_TIERS, EngineConfig, ScoringEngine
    from canvas_app.fusion.evidence import voice_evidence
    from canvas_app.maintenance.scenario import COMMANDS
    from canvas_app.server.runtime import default_targets
    tg = default_targets()
    by = {t.id: t for t in tg}
    a, b = "blade_7", "combustor"                # 19 Dec: voice blade 7, hand on the combustor
    assert a in by and b in by
    cfg = EngineConfig()
    cfg.conflict_ask_tiers = DEMO_CONFLICT_ASK_TIERS
    e = ScoringEngine(COMMANDS, cfg)

    def decide(cmd, vq=0.9, gq=0.6):
        evid = {"voice": voice_evidence({cmd: 1.0}, {a: 1.0}, vq),
                "gesture": hand(gesture_q=gq)}
        return e.decide(evid, tg)

    def hand(gesture_q):
        from canvas_app.fusion.types import ModalityEvidence
        return ModalityEvidence("gesture", None, {b: 0.95}, gesture_q, True)

    d = decide("inspect")                          # safe: the equation picks the clearer input (voice here)
    assert d.kind == "execute" and d.best.candidate.target == a and "equation" in d.reason
    assert d.extra.get("conflict_resolved") == "equation"
    d = decide("inspect", vq=0.55, gq=0.95)        # the hand clearer: the hand wins (equal base weights)
    assert d.kind == "execute" and d.best.candidate.target == b
    d = decide("remove")                           # risky: still asks
    assert d.kind == "clarify" and d.reason == "inputs disagree"
    assert EngineConfig().conflict_ask_tiers == ("safe", "high", "default")   # trials: every conflict asks


def ev_(name, cmd, tgt):
    return ev(name, cmd, tgt)
