"""Evaluation scripts: offline re-decision of conflict trials (baselines) and false activations."""
import json

from canvas_app.evaluation import false_activations, trials_eval
from canvas_app.fusion.engine import EngineConfig, ScoringEngine
from canvas_app.fusion.evidence import voice_evidence
from canvas_app.fusion.types import ModalityEvidence
from canvas_app.maintenance.scenario import COMMANDS
from canvas_app.trials.runner import Trial, grid_targets, score_outcome
from dataclasses import asdict


def _record(index, condition, goal, said, ev, spacing=0.15, gates=(1.0, 1.0)):
    """A trial record exactly as trials/runner.py writes it, decided by the real engine."""
    targets = grid_targets(6, spacing, 0.035)
    eng = ScoringEngine(COMMANDS, EngineConfig())
    dec = eng.decide(ev, targets, *gates)
    expected = "clarify" if condition == "conflict" else f"execute:{goal}"
    tr = Trial(index, condition, spacing, "quiet", goal, said, expected, "")
    best = dec.best.candidate if dec.best else None
    info = {"evidence": {k: {"quality": v.quality, "cmd": v.command_probs, "tgt": v.target_probs}
                         for k, v in ev.items()}}
    return asdict(tr) | {"kind": dec.kind,
                         "outcome": score_outcome(tr, dec.kind, best and best.target, best and best.command),
                         "latency_s": 0.8, "snr_db": 20.0, "participant": "P01", "run": "P01_x",
                         "targets": [{"id": t.id, "x": t.x, "y": t.y, "r": t.r} for t in targets],
                         "result": {"decision": dec.as_dict(top_k=6), "info": info}}


def _gesture(tgt, cmd=None, q=0.9):
    return ModalityEvidence("gesture", cmd, tgt, q, True)


def test_conflict_proposed_asks_rule_baseline_guesses():
    # voice says "mark target 2", hand clearly points at target 5
    ev = {"voice": voice_evidence({"mark": 1.0}, {"t2": 1.0}, 0.9),
          "gesture": _gesture({"t5": 0.95, "t4": 0.05})}
    rec = _record(0, "conflict", "t5", "t2", ev)
    assert rec["outcome"] == "correct"                       # the live system asked
    rows = [rec, _record(1, "point_deictic", "t3", None,
                         {"voice": voice_evidence({"mark": 1.0}, None, 0.9), "gesture": _gesture({"t3": 0.9, "t2": 0.1})})]
    res = trials_eval.evaluate(rows)
    t0, t1 = res["table"]
    assert t0["proposed"] == "correct" and t0["speech_over_gesture"] == "wrong"
    assert t1["proposed"] == "correct" and t1["speech_over_gesture"] == "correct"
    assert res["replay_agreement"] == 1.0
    assert res["conflict"]["proposed"]["asked"] == 1.0
    assert res["conflict"]["speech_over_gesture"]["silently_wrong"] == 1.0


def test_timeout_trials_and_outputs(tmp_path):
    ev = {"voice": voice_evidence({"mark": 1.0}, {"t1": 1.0}, 0.9)}
    rec = _record(0, "voice_named", "t1", "t1", ev)
    timeout = dict(rec, kind="timeout", outcome="missed", result=None, latency_s=None, index=1)
    res = trials_eval.evaluate([rec, timeout])
    assert all(timeout_row == "missed" for m, timeout_row in res["table"][1].items() if m in trials_eval.METHODS)
    trials_eval.write_outputs(res, tmp_path)
    assert (tmp_path / "outcomes.csv").is_file() and (tmp_path / "by_condition.csv").is_file()
    assert json.loads((tmp_path / "trials_eval.json").read_text())["n_trials"] == 2


def test_false_activations_gate_variants():
    # fist (destructive reset) with the hand outside the active area: the rule gate blocks it
    feats = {"gesture_conf": 0.9, "in_region": 0.0, "face_present": 1.0, "yaw_abs": 5.0, "pitch_abs": 5.0,
             "speech_cmd": 0.0, "asr_conf": 0.0}
    d = {"kind": "ignore", "gates": {"G_toggle": 1.0, "I_intent": 0.0},
         "info": {"intent": {"features": feats, "reason": "hand outside the active area"},
                  "evidence": {"gesture": {"quality": 0.9, "cmd": {"reset": 1.0}, "tgt": None}}}}
    out = false_activations.count([d])
    assert out["as_logged"]["activations"] == 0
    assert out["rule_gate"]["activations"] == 0
    assert out["no_gate"]["activations"] == 1
