"""Weight network and learned intent gate on synthetic data (no torch needed)."""
import numpy as np
import pytest

from canvas_app.fusion.learned_weights import LearnedWeights, accuracy, features_from, fit
from canvas_app.gating.gates import INTENT_FEATURES, IntentGate
from canvas_app.learning.train_intent import export_onnx, fit_logreg, predict, threshold_for_far

BASE = {"voice": 0.5, "gesture": 0.3, "gaze": 0.2}


def test_from_base_reproduces_rule_weights():
    lw = LearnedWeights.from_base(BASE)
    w = lw.weights(features_from({"voice": 1, "gesture": 1, "gaze": 1}, {}, {}))
    assert w == pytest.approx([0.5, 0.3, 0.2])
    w = lw.weights(features_from({"voice": 1, "gesture": 1}, {}, {}))      # gaze absent
    assert w == pytest.approx([0.625, 0.375, 0.0])


def make_samples(n, rng):
    """Two candidates. Quiet room: voice right. Noisy room (low voice quality): voice wrong, pointing right."""
    out = []
    for _ in range(n):
        noisy = rng.random() < 0.5
        vq = rng.uniform(0.1, 0.3) if noisy else rng.uniform(0.8, 1.0)
        gt = int(rng.integers(2))
        v = np.zeros(2)
        v[1 - gt if noisy else gt] = 0.85
        v[v == 0] = 0.15
        g = np.zeros(2)
        g_right = noisy or rng.random() < 0.3          # in a quiet room pointing is often sloppy
        g[gt if g_right else 1 - gt] = 0.6
        g[g == 0] = 0.4
        P = np.stack([v, g, np.full(2, 0.5)], 1)
        f = features_from({"voice": 1, "gesture": 1}, {"voice": vq, "gesture": 1.0}, {"voice": 0.85, "gesture": 0.6})
        out.append({"f": f, "P": P, "F": np.zeros(2), "gt": gt})
    return out


def test_weight_network_learns_to_distrust_noisy_voice():
    rng = np.random.default_rng(0)
    train, test = make_samples(200, rng), make_samples(200, rng)
    rule = LearnedWeights.from_base(BASE)
    learned = fit(train, BASE, steps=400)
    assert accuracy(rule, test) < 0.6
    assert accuracy(learned, test) > 0.95
    quiet = features_from({"voice": 1, "gesture": 1}, {"voice": 0.95, "gesture": 1}, {"voice": .85, "gesture": .6})
    noisy = features_from({"voice": 1, "gesture": 1}, {"voice": 0.15, "gesture": 1}, {"voice": .85, "gesture": .6})
    assert learned.weights(noisy)[0] < learned.weights(quiet)[0]


def test_intent_gate_export_and_runtime_load(tmp_path):
    rng = np.random.default_rng(0)
    n = 400
    X = np.zeros((n, len(INTENT_FEATURES)))
    y = (np.arange(n) % 2).astype(int)
    i_conf, i_speed = INTENT_FEATURES.index("gesture_conf"), INTENT_FEATURES.index("speed_max")
    X[:, i_conf] = np.where(y == 1, rng.uniform(0.7, 1.0, n), rng.uniform(0.0, 0.6, n))
    X[:, i_speed] = np.where(y == 1, rng.uniform(2, 6, n), rng.uniform(4, 14, n))
    X[:, INTENT_FEATURES.index("face_present")] = 1
    X[:, INTENT_FEATURES.index("in_region")] = 1
    m = fit_logreg(X, y)
    thr = threshold_for_far(predict(m, X[y == 0]), 0.01)
    path = tmp_path / "intent_gate.onnx"
    export_onnx(m, thr, path, {})
    gate = IntentGate(path)
    assert gate.mode == "learned" and gate.threshold == pytest.approx(thr)
    deliberate = dict(zip(INTENT_FEATURES, X[y == 1][0]))
    incidental = dict(zip(INTENT_FEATURES, X[y == 0][0]))
    assert gate(deliberate).value == 1.0
    assert gate(incidental).value == 0.0
    # hard rule still wins: looking away
    away = dict(deliberate, yaw_abs=70.0)
    assert gate(away).value == 0.0 and "facing" in gate(away).reason
