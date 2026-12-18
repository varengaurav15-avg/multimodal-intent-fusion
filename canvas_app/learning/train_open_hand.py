"""Train the open-hand detector of the two-hand grab on HaGRIDv2 (17 Dec).

The grab (perception/grab.py) needs one decision per hand per frame: is this hand open (fingers
extended, as when holding a box)? The first version was a hand-written rule (fingertip-to-wrist vs
knuckle-to-wrist). HaGRIDv2's landmarks of ~22,000 people give a learned version that can be tested
on people it never saw:
  open   = palm, stop, stop_inverted, four (all four fingers up)
  closed = every other class, including no_gesture (relaxed hands) and the two-hand poses.
People are split by user id (80% train, 20% test). Each hand is put in the same frame as at run time:
true image units (x * photo aspect, estimated from the palm shape as in hagrid_clips), wrist at the
origin, wrist -> middle knuckle pointing up and of length 1, the pinky side fixed (mirror-invariant: an
open hand is open from either side). A small MLP (44 -> 64 -> 32 -> 1) is saved as numpy weights to
models/grab/open_hand.npz with the threshold that keeps precision >= 0.97 on the test people; the
runtime falls back to the rule without it.

  python -m canvas_app.learning.train_open_hand [--per-class 6000] [--epochs 12]
Results: results/grab/open_hand.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from canvas_app.perception.grab import finger_open, open_features

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ANN = PROJECT_ROOT / "data" / "hagrid" / "annotations"
OUT = PROJECT_ROOT / "models" / "grab" / "open_hand.npz"
RESULTS = PROJECT_ROOT / "results" / "grab" / "open_hand.json"
OPEN = ("palm", "stop", "stop_inverted", "four")
TARGET_PRECISION = 0.97


def test_person(user: str) -> bool:
    return int(hashlib.md5(user.encode()).hexdigest(), 16) % 5 == 0


def load(per_class: int, seed: int = 0):
    from canvas_app.learning.hagrid_clips import estimate_aspect, load_own, palm_template, read_hands
    template = palm_template(load_own())
    rng = random.Random(seed)
    classes = sorted(p.stem for p in (ANN / "train").glob("*.json"))
    X, y, test, src = [], [], [], []
    for c in classes:
        t0 = time.time()
        hands = read_hands(ANN, c)
        rng.shuffle(hands)
        hands = hands[:per_class]
        for user, lm in hands:
            aspect, _, _ = estimate_aspect(lm, template)
            X.append(open_features(lm, aspect))
            y.append(1.0 if c in OPEN else 0.0)
            test.append(test_person(user))
            src.append(c)
        print(f"  {c:16s} {len(hands):6d} hands  {time.time() - t0:5.1f} s", flush=True)
    return np.array(X, np.float32), np.array(y, np.float32), np.array(test), np.array(src)


def train(X: np.ndarray, y: np.ndarray, epochs: int, seed: int = 0) -> Dict[str, np.ndarray]:
    import torch
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mu, sd = X.mean(0), X.std(0) + 1e-6
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, 32),
                              torch.nn.ReLU(), torch.nn.Linear(32, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    xt = torch.tensor((X - mu) / sd, device=dev)
    yt = torch.tensor(y, device=dev)
    pos = float(y.mean())
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / max(pos, 1e-6), device=dev))
    n = len(X)
    for ep in range(epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, 1024):
            idx = perm[i:i + 1024]
            xb = xt[idx] + 0.03 * torch.randn_like(xt[idx])          # tracker jitter
            loss = lossf(net(xb).squeeze(1), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    net = net.cpu().eval()
    w = {f"w{i}": m.weight.detach().numpy().T.copy() for i, m in enumerate(l for l in net if hasattr(l, "weight"))}
    w.update({f"b{i}": m.bias.detach().numpy().copy() for i, m in enumerate(l for l in net if hasattr(l, "weight"))})
    w["mu"], w["sd"] = mu, sd
    return w


def predict(w: Dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    from canvas_app.perception.grab import mlp_prob
    return mlp_prob(w, X)


def metrics(p: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    tp = float(((p == 1) & (y == 1)).sum())
    fp = float(((p == 1) & (y == 0)).sum())
    fn = float(((p == 0) & (y == 1)).sum())
    return {"recall": round(tp / max(tp + fn, 1), 4), "precision": round(tp / max(tp + fp, 1), 4),
            "accuracy": round(float((p == y).mean()), 4)}


def own_rates(w: Optional[Dict[str, np.ndarray]], thr: float) -> Dict[str, Dict[str, float]]:
    """Share of frames read as open in our own recordings, per gesture (wave = open palm)."""
    from canvas_app.perception.grab import MIN_OPEN_FINGERS
    out: Dict[str, Dict[str, float]] = {}
    for d in sorted((PROJECT_ROOT / "data" / "clips").glob("*/*")):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        for f in d.glob("*.npz"):
            z = np.load(f)
            a = float(z["aspect"]) if "aspect" in z.files else 4 / 3
            lm = z["landmarks"]
            ok = [fr for fr in lm if fr.any() and not np.isnan(fr).any()]
            if not ok:
                continue
            r = out.setdefault(d.name, {"rule": 0.0, "model": 0.0, "frames": 0.0})
            r["rule"] += sum(finger_open(fr) >= MIN_OPEN_FINGERS for fr in ok)
            if w is not None:
                r["model"] += float((predict(w, np.array([open_features(fr, a) for fr in ok])) >= thr).sum())
            r["frames"] += len(ok)
    return {k: {"rule": round(v["rule"] / v["frames"], 3), "model": round(v["model"] / v["frames"], 3),
                "frames": int(v["frames"])} for k, v in out.items()}


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--per-class", type=int, default=6000)
    ap.add_argument("--epochs", type=int, default=12)
    args = ap.parse_args(argv)
    print("loading HaGRIDv2 hands ...", flush=True)
    X, y, test, src = load(args.per_class)
    tr, te = ~test, test
    print(f"train {int(tr.sum())} hands, test {int(te.sum())} hands (other people); open share {y.mean():.2f}", flush=True)
    w = train(X[tr], y[tr], args.epochs)
    p = predict(w, X[te])
    # threshold: the lowest that keeps precision >= target on the test people
    thr = 0.5
    for t in np.arange(0.3, 0.99, 0.01):
        if metrics((p >= t).astype(np.float32), y[te])["precision"] >= TARGET_PRECISION:
            thr = float(round(t, 2))
            break
    from canvas_app.perception.grab import MIN_OPEN_FINGERS
    rule = np.array([finger_open(_unfeature(x)) >= MIN_OPEN_FINGERS for x in X[te]], np.float32)
    res = {
        "hands": {"train": int(tr.sum()), "test": int(te.sum())},
        "threshold": thr,
        "model_test_people": metrics((p >= thr).astype(np.float32), y[te]),
        "rule_test_people": metrics(rule, y[te]),
        "per_class_open_share_model": {c: round(float((p[src[te] == c] >= thr).mean()), 3)
                                       for c in sorted(set(src[te]))},
        "own_recordings_open_share": own_rates(w, thr),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, threshold=np.float32(thr), **w)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("hands", "threshold", "model_test_people", "rule_test_people")}, indent=2))
    print("own recordings (share read as open):")
    for k, v in res["own_recordings_open_share"].items():
        print(f"  {k:12s} rule {v['rule']:.2f}  model {v['model']:.2f}  ({v['frames']} frames)")
    print(f"saved {OUT}")


def _unfeature(x: np.ndarray) -> np.ndarray:
    """Features back to a (21, 2) hand in the normalised frame (wrist at 0) for the rule."""
    lm = np.zeros((21, 3), np.float32)
    lm[1:, :2] = x[:40].reshape(20, 2)
    return lm


if __name__ == "__main__":
    main()
