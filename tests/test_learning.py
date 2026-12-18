"""Gesture pipeline tests: features, augmentation, models, ONNX export, training loop."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from synthetic import make_dataset  # noqa: E402

from canvas_app.common.vocabulary import ALL_CLASSES
from canvas_app.learning import augment as A
from canvas_app.learning import features as F
from canvas_app.learning.models import HAND_EDGES, MODELS, build_model


def test_hand_edges_match_mediapipe():
    import mediapipe as mp
    mp_edges = {(c.start, c.end) for c in mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS}
    assert {tuple(sorted(e)) for e in HAND_EDGES} == {tuple(sorted(e)) for e in mp_edges}


def test_features_shape_and_invariance():
    rng = np.random.default_rng(0)
    lm = rng.uniform(0.3, 0.6, (40, 21, 3)).astype(np.float32)
    f1 = F.make_features(lm, "Right")
    assert f1.shape == (32, 21, 5) and np.all(f1[..., 4] == 1)
    # moving the whole clip or scaling it about the wrist must not change the features
    shifted = lm.copy(); shifted[..., :2] += 0.1
    assert np.allclose(F.make_features(shifted, "Right"), f1, atol=1e-5)
    assert np.all(F.make_features(lm, "left")[..., 4] == -1)


def test_features_fill_and_reject_missing():
    lm = np.random.default_rng(1).uniform(0.3, 0.6, (30, 21, 3)).astype(np.float32)
    lm[5] = np.nan
    assert F.make_features(lm, "Right") is not None
    lm[:20] = np.nan
    assert F.make_features(lm, "Right") is None


def test_augment_never_mirrors():
    rng = np.random.default_rng(0)
    clip = np.zeros((32, 21, 5), np.float32)
    clip[:, :, 2] = np.linspace(0, -3, 32)[:, None]    # leftward path
    clip[..., 4] = 1
    for _ in range(200):
        out = A.augment(clip, rng)
        assert out[-1, 0, 2] < 0            # still moves left
        assert np.all(out[..., 4] == 1)     # handedness untouched


def _turn_deg(path):
    v = np.diff(path, axis=0)
    v = v[np.linalg.norm(v, axis=1) > 1e-6]
    a = np.arctan2(v[:, 1], v[:, 0])
    return abs(np.angle(np.exp(1j * np.diff(a))).sum()) * 180 / np.pi


def test_wander_moves_pose_gestures_only_and_never_draws_a_circle():
    rng = np.random.default_rng(0)
    for _ in range(300):
        p = A.wander_path(32, rng)
        assert np.linalg.norm(p[-1] - p[0]) <= A.WANDER_MAX + 1e-3
        assert _turn_deg(p) < 180          # a loop would turn ~360
    clip = np.zeros((32, 21, 5), np.float32)
    moved = lambda label: any(np.abs(A.augment(clip, rng, label)[..., 2:4]).max() > 0.5 for _ in range(40))
    assert moved("point") and moved(ALL_CLASSES.index("fist"))
    assert not moved("swipe_left") and not moved("loop") and not moved("none")


def test_finger_lengths_keep_wrist_and_path_consistent():
    rng = np.random.default_rng(1)
    clip = rng.normal(0, 1, (32, 21, 5)).astype(np.float32)
    clip[:, 0, 0:2] = 0.0                                   # shape: wrist at the origin
    clip[..., 2:4] = clip[..., 0:2] + np.linspace(0, 2, 32)[:, None, None]
    out = A.finger_lengths(clip, rng)
    assert np.allclose(out[:, 0], clip[:, 0])               # wrist untouched
    assert np.allclose(out[..., 2:4] - out[..., 0:2], clip[..., 2:4] - clip[..., 0:2], atol=1e-5)
    assert not np.allclose(out[:, 8, 0:2], clip[:, 8, 0:2])


def test_ensemble_onnx_averages_member_probabilities(tmp_path):
    import onnxruntime as ort
    from canvas_app.learning.ensemble import build
    torch.manual_seed(0)
    members, temps = [], [1.3, 0.8]
    for i, t in enumerate(temps):
        m = build_model("cnn", len(ALL_CLASSES)).eval()
        d = tmp_path / f"m{i}"
        d.mkdir()
        torch.save(m.state_dict(), d / "cnn.pt")
        (d / "cnn.json").write_text(json.dumps({"model": "cnn", "classes": ALL_CLASSES, "temperature": t,
                                                "tau": 0.9 + i * 0.05}))
        members.append((m, t, d))
    meta = build([d for _, _, d in members], tmp_path / "ens")
    assert meta["temperature"] == 1.0 and abs(meta["tau"] - 0.925) < 1e-6
    x = torch.randn(3, 32, 21, 5)
    with torch.no_grad():
        want = torch.stack([torch.softmax(m(x) / t, 1) for m, t, _ in members]).mean(0).numpy()
    sess = ort.InferenceSession(str(tmp_path / "ens" / "ensemble.onnx"), providers=["CPUExecutionProvider"])
    logits, emb = sess.run(None, {"x": x.numpy()})
    assert np.allclose(np.exp(logits), want, atol=1e-5)
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5)
    # thresholds chosen on strangers are written into the ensemble's own json and read back live
    from canvas_app.learning.recognizer import GestureRecognizer
    from canvas_app.learning.stranger_eval import apply_thresholds, model_name
    (tmp_path / "ens" / "active.json").write_text(json.dumps({"name": "ensemble"}))
    assert model_name(tmp_path / "ens") == "ensemble"
    assert GestureRecognizer("ensemble", model_dir=tmp_path / "ens").confirm == 3      # default
    apply_thresholds(tmp_path / "ens", 0.85, {"fist": 0.99}, confirm_frames=2)
    rec = GestureRecognizer("ensemble", model_dir=tmp_path / "ens")
    assert (rec.tau, rec.tau_class, rec.confirm) == (0.85, {"fist": 0.99}, 2)


@pytest.mark.parametrize("name", sorted(MODELS))
def test_models_forward_backward_and_static_input(name):
    m = build_model(name, len(ALL_CLASSES))
    x = torch.randn(4, 32, 21, 5, requires_grad=True)
    out = m(x)
    assert out.shape == (4, len(ALL_CLASSES))
    out.sum().backward()
    m.replace_head(34)
    assert m(x).shape == (4, 34)


def test_lopo_and_final_end_to_end(tmp_path):
    from canvas_app.learning import train as T
    make_dataset(tmp_path / "clips", users=4, per_class=10)
    T.main(["--model", "cnn", "--data", str(tmp_path / "clips"), "--results", str(tmp_path / "res"),
            "--epochs", "25"])
    r = json.loads((tmp_path / "res" / "cnn_lopo.json").read_text())
    assert len(r["folds"]) == 4 and 0.0 <= r["mean"]["false_activation_rate"] <= 1.0
    # scored the live way too (replay + after the 2-take quick setup), recipe recorded for select_best
    for k in ("live_recall", "live_wrong", "live_false_fire", "live_score", "personal_live_recall"):
        assert k in r["mean"], k
    assert r["recipe"]["crops"] is True
    T.main(["--model", "cnn", "--final", "--data", str(tmp_path / "clips"), "--out", str(tmp_path / "out"),
            "--epochs", "25"])
    meta = json.loads((tmp_path / "out" / "cnn.json").read_text())
    assert meta["classes"] == ALL_CLASSES and 0.3 <= meta["tau"] <= 0.995
    assert (tmp_path / "out" / "cnn.onnx").exists()


def test_threshold_respects_far_target():
    from canvas_app.learning.train import NONE_IDX, choose_threshold
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(9), 500)
    labels = np.full(500, NONE_IDX)
    tau = choose_threshold(probs, labels, 0.01)
    pred, conf = probs.argmax(1), probs.max(1)
    assert ((pred != NONE_IDX) & (conf >= tau)).mean() <= 0.01


def test_pretrain_parser_and_backbone_transfer(tmp_path):
    from canvas_app.learning import pretrain_hagrid as P
    from canvas_app.learning.train import load_backbone
    rng = np.random.default_rng(0)
    ann = {}
    for i in range(120):
        pts = rng.uniform(0.2, 0.8, (21, 2)).tolist()
        ann[f"img{i}"] = {"bboxes": [[0, 0, 1, 1], [0, 0, 1, 1]], "labels": ["peace" if i % 2 else "fist", "no_gesture"],
                          "hand_landmarks": [pts, []], "user_id": f"u{i % 30}"}
    (tmp_path / "ann").mkdir()
    (tmp_path / "ann" / "train.json").write_text(json.dumps(ann))
    P.main(["--ann", str(tmp_path / "ann"), "--model", "stgcn", "--epochs", "1", "--out", str(tmp_path / "pre")])
    m = build_model("stgcn", len(ALL_CLASSES))
    before = m.head[1].weight.clone()
    load_backbone(m, tmp_path / "pre" / "stgcn_hagrid.pt")
    assert torch.equal(before, m.head[1].weight)  # head untouched, backbone loaded


def test_recognizer_fires_once_per_gesture(tmp_path):
    from canvas_app.common.packet import HandState, PointingRay
    from canvas_app.learning import train as T
    from canvas_app.learning.recognizer import GestureRecognizer
    make_dataset(tmp_path / "clips", users=4, per_class=10)
    T.main(["--model", "transformer", "--final", "--data", str(tmp_path / "clips"),
            "--out", str(tmp_path / "out"), "--epochs", "30"])
    rec = GestureRecognizer("transformer", tmp_path / "out", tau=0.0, confirm_frames=2)
    z = np.load(next((tmp_path / "clips" / "U0" / "swipe_down").glob("*.npz")))
    lm = z["landmarks"]
    fired = []
    for i, frame in enumerate(np.concatenate([lm, lm[-1:].repeat(15, 0)])):
        if np.isnan(frame).any():
            frame = lm[0]
        hs = HandState(frame, "Right", 0.9, PointingRay((0, 0), (0, -1)), (0.5, 0.5))
        fired += rec.update([hs], i / 30.0)
    assert len(fired) <= 1   # never repeats while the hand stays in the same gesture


def test_class_weights_absent_classes_get_zero():
    # Jester has 3 of our 9 classes; a large weight on absent classes + label smoothing made
    # the pre-trained model predict classes that were never in the data (val accuracy ~0).
    from types import SimpleNamespace
    from canvas_app.learning.dataset import class_weights
    clips = ([SimpleNamespace(label=2)] * 3039 + [SimpleNamespace(label=5)] * 2468      # Jester's real counts
             + [SimpleNamespace(label=8)] * 6000)
    w = class_weights(clips, len(ALL_CLASSES)).numpy()
    assert all(w[k] == 0 for k in range(len(ALL_CLASSES)) if k not in (2, 5, 8))
    assert w[5] > w[2] > w[8] > 0 and abs(w[[2, 5, 8]].mean() - 1.0) < 1e-6
    logits = torch.zeros(1, len(ALL_CLASSES), requires_grad=True)
    loss = torch.nn.CrossEntropyLoss(weight=torch.tensor(w), label_smoothing=0.05)(logits, torch.tensor([8]))
    loss.backward()
    assert int(torch.argmin(logits.grad)) == 8      # the gradient step favours the true class
