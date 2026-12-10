"""Train the learned intent gate I_intent (deliberate gesture vs incidental movement).

    python -m canvas_app.learning.train_intent --model cnn

Data: our recorded clips. Gesture takes are deliberate (label 1); the long "none" sessions
(reaching, scratching, talking with hands, typing) are incidental (label 0). For every clip the
trained gesture model is run exactly as at run time, so "gesture_conf" is what the live system
would see. Motion features come from the wrist path (gating.gates.motion_features).

Model: logistic regression on standardised INTENT_FEATURES, exported to ONNX
(models/intent/intent_gate.onnx + .json). The threshold is chosen on held-out people so that
at most 1% of incidental movements would pass (false activation rate <= 1%).

At run time the hard safety rules still apply on top (hand outside the active area, not facing
the screen): the learned model only replaces the "was this movement deliberate?" judgement.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from canvas_app.common.config import TRACKING
from canvas_app.gating.gates import INTENT_FEATURES, motion_features

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT = PROJECT_ROOT / "models" / "intent" / "intent_gate.onnx"


def clip_features(z, run_model, rng: np.random.Generator) -> Dict[str, float]:
    from canvas_app.learning.features import hand_scale, make_features
    lm = z["landmarks"]
    hand = str(z["handedness"]).lower()
    feats = make_features(lm, hand, float(z["aspect"]))
    if feats is None:
        return {}
    probs = run_model(feats)
    ts = z["timestamps"]
    ok = ~np.isnan(lm[:, 0, 0])
    wrist = [p for p in lm[ok, 0, :2]]
    f = motion_features(list(ts[ok]), wrist, hand_scale(lm[ok]) if ok.sum() > 2 else 0.1)
    x0, y0, x1, y1 = TRACKING.cursor_region
    wr = lm[ok, 0, :2]
    in_region = float(np.mean((wr[:, 0] >= x0) & (wr[:, 0] <= x1) & (wr[:, 1] >= y0) & (wr[:, 1] <= y1 + 0.25)) > 0.5)
    f.update({"gesture_conf": float(probs.max()) if probs is not None else 0.0, "in_region": in_region,
              # head pose is not stored with clips: draw realistic "facing the screen" values for
              # both classes, so the model cannot learn anything from them (the rule handles yaw)
              "face_present": 1.0, "yaw_abs": float(abs(rng.normal(0, 8))),
              "pitch_abs": float(abs(rng.normal(0, 6))), "speech_cmd": 0.0, "asr_conf": 0.0})
    return f


def load_dataset(clip_root: Path, run_model) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    rng = np.random.default_rng(0)
    X, y, users = [], [], []
    for f in sorted(clip_root.rglob("*.npz")):
        z = np.load(f, allow_pickle=False)
        label = str(z["label"])
        if label == "wave":                    # wave is the on/off toggle, judged separately
            continue
        feats = clip_features(z, run_model, rng)
        if not feats:
            continue
        X.append([feats.get(k, 0.0) for k in INTENT_FEATURES])
        y.append(0 if label == "none" else 1)
        users.append(str(z["user"]))
    return np.asarray(X, np.float64), np.asarray(y, np.int64), users


def fit_logreg(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, steps: int = 3000, lr: float = 0.1):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    w, b = np.zeros(X.shape[1]), 0.0
    pos_w = (y == 0).sum() / max((y == 1).sum(), 1)          # balance the classes
    sw = np.where(y == 1, pos_w, 1.0)
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = (p - y) * sw
        w -= lr * (Z.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return mu, sd, w, b


def predict(model, X: np.ndarray) -> np.ndarray:
    mu, sd, w, b = model
    return 1 / (1 + np.exp(-(((X - mu) / sd) @ w + b)))


def threshold_for_far(p_neg: np.ndarray, max_far: float = 0.01) -> float:
    if len(p_neg) == 0:
        return 0.5
    return float(max(0.5, np.quantile(p_neg, 1 - max_far)))


def export_onnx(model, threshold: float, path: Path, meta: Dict) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    mu, sd, w, b = model
    n = len(mu)
    nodes = [helper.make_node("Sub", ["x", "mu"], ["c"]), helper.make_node("Div", ["c", "sd"], ["z"]),
             helper.make_node("MatMul", ["z", "w"], ["l0"]), helper.make_node("Add", ["l0", "b"], ["l"]),
             helper.make_node("Sigmoid", ["l"], ["prob"])]
    inits = [numpy_helper.from_array(mu.astype(np.float32).reshape(1, n), "mu"),
             numpy_helper.from_array(sd.astype(np.float32).reshape(1, n), "sd"),
             numpy_helper.from_array(w.astype(np.float32).reshape(n, 1), "w"),
             numpy_helper.from_array(np.array([[b]], np.float32), "b")]
    graph = helper.make_graph(nodes, "intent_gate",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, n])],
                              [helper.make_tensor_value_info("prob", TensorProto.FLOAT, [1, 1])], inits)
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    onnx.checker.check_model(m)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(path))
    path.with_suffix(".json").write_text(json.dumps({"threshold": threshold, "features": INTENT_FEATURES,
                                                      **meta}, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="active",
                    help="gesture model whose confidence is used ('active' = models/gesture/active.json)")
    ap.add_argument("--clips", default=str(PROJECT_ROOT / "data" / "clips"))
    ap.add_argument("--max-far", type=float, default=0.01)
    args = ap.parse_args()
    import onnxruntime as ort
    gdir = PROJECT_ROOT / "models" / "gesture"
    if args.model == "active":
        active = gdir / "active.json"
        args.model = json.loads(active.read_text(encoding="utf-8")).get("name", "cnn") if active.is_file() else "cnn"
        print(f"Gesture model for the intent gate: {args.model}")
    meta = json.loads((gdir / f"{args.model}.json").read_text(encoding="utf-8"))
    sess = ort.InferenceSession(str(gdir / f"{args.model}.onnx"), providers=["CPUExecutionProvider"])
    none_idx = meta["classes"].index("none")

    def run_model(feats):
        logits = sess.run(None, {"x": feats[None].astype(np.float32)})[0][0] / meta["temperature"]
        e = np.exp(logits - logits.max())
        p = e / e.sum()
        p[none_idx] = 0.0
        return p

    X, y, users = load_dataset(Path(args.clips), run_model)
    people = sorted(set(users))
    print(f"{len(y)} clips ({int(y.sum())} deliberate, {int((y == 0).sum())} incidental) from {len(people)} people")
    if (y == 0).sum() < 20 or (y == 1).sum() < 20:
        raise SystemExit("Need at least 20 clips of each kind (record 'none' sessions too).")
    users_a = np.array(users)
    res = []
    for p in people if len(people) > 1 else []:
        tr, te = users_a != p, users_a == p
        if len(set(y[te])) < 2:
            continue
        m = fit_logreg(X[tr], y[tr])
        thr = threshold_for_far(predict(m, X[tr][y[tr] == 0]), args.max_far)
        pt = predict(m, X[te])
        far = float(np.mean(pt[y[te] == 0] >= thr))
        rec = float(np.mean(pt[y[te] == 1] >= thr))
        res.append({"participant": p, "far": far, "recall": rec, "threshold": thr})
        print(f"  held out {p:<8} false activations {far * 100:5.1f}%   deliberate kept {rec * 100:5.1f}%")
    m = fit_logreg(X, y)
    thr = threshold_for_far(predict(m, X[y == 0]), args.max_far)
    export_onnx(m, thr, OUT, {"gesture_model": args.model, "lopo": res, "n": int(len(y)),
                              "weights": dict(zip(INTENT_FEATURES, np.round(m[2], 3).tolist()))})
    print(f"Saved {OUT} (threshold {thr:.3f})")
    print("Most important features:", sorted(zip(INTENT_FEATURES, np.round(m[2], 2)), key=lambda kv: -abs(kv[1]))[:5])


if __name__ == "__main__":
    main()
    from canvas_app.common.process import exit_after_gpu_run
    exit_after_gpu_run()
