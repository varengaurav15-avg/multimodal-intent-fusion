"""Learned modality weights w_k (the "weight network"), trained on conflict-trial logs.

w = softmax over present modalities of  z_k = b_k + W_k . f
  f = [present_k, quality_k, confidence_k for k in voice, gesture, gaze]   (9 numbers)
  confidence_k = the modality's top target probability (how peaked its opinion is)

Starts exactly at the rule weights (b_k = log base_k, W = 0), so an untrained or missing
file changes nothing. Pure numpy: no torch needed at run time.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

MODS = ("voice", "gesture", "gaze")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = PROJECT_ROOT / "models" / "fusion" / "weights.json"


def features_from(present: Dict[str, float], quality: Dict[str, float], conf: Dict[str, float]) -> np.ndarray:
    return np.array([v for k in MODS for v in (float(present.get(k, 0.0)), float(quality.get(k, 0.0)),
                                                 float(conf.get(k, 0.0)))], np.float64)


def features_from_evidence(evidence) -> np.ndarray:
    present, quality, conf = {}, {}, {}
    for k, ev in evidence.items():
        present[k] = float(ev.present and ev.informative)
        quality[k] = float(ev.quality)
        tp = ev.target_probs or {}
        s = sum(tp.values())
        conf[k] = max(tp.values()) / s if tp and s > 0 else 0.0
    return features_from(present, quality, conf)


def softmax_masked(z: np.ndarray, mask: np.ndarray) -> np.ndarray:
    z = np.where(mask, z, -np.inf)
    if not mask.any():
        return np.zeros_like(z)
    e = np.exp(z - z[mask].max())
    e[~mask] = 0.0
    return e / e.sum()


class LearnedWeights:
    def __init__(self, W: np.ndarray, b: np.ndarray, meta: Optional[Dict] = None) -> None:
        self.W, self.b, self.meta = np.asarray(W, np.float64), np.asarray(b, np.float64), meta or {}

    @classmethod
    def from_base(cls, base: Dict[str, float]) -> "LearnedWeights":
        return cls(np.zeros((3, 9)), np.log(np.array([max(base.get(k, 1e-3), 1e-3) for k in MODS])))

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> Optional["LearnedWeights"]:
        path = Path(path)
        if not path.is_file():
            return None
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(np.array(d["W"]), np.array(d["b"]), d.get("meta", {}))

    def save(self, path: Path = DEFAULT_PATH) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"W": self.W.tolist(), "b": self.b.tolist(), "meta": self.meta}, indent=2),
                        encoding="utf-8")

    def weights(self, f: np.ndarray) -> np.ndarray:
        mask = f[0::3] > 0                      # present flags
        return softmax_masked(self.b + self.W @ f, mask)

    def __call__(self, evidence, base: Dict[str, float]) -> Dict[str, float]:
        """ScoringEngine weight_fn signature."""
        w = self.weights(features_from_evidence(evidence))
        return {k: float(w[i]) for i, k in enumerate(MODS)}


# ------------------------------------------------------------------ training (numpy)
def score(w: np.ndarray, P: np.ndarray, F: np.ndarray, lam) -> np.ndarray:
    """P: (n_cands, 3) per-modality probabilities; F: (n_cands,) friction;
    lam: one number, or (n_cands,) lambda_c of each candidate's command tier."""
    return P @ w - lam * F


def fit(samples: Sequence[Dict], base: Dict[str, float], lam: float = 0.1, temp: float = 0.05,
        l2: float = 0.05, steps: int = 1500, lr: float = 0.05) -> LearnedWeights:
    """samples: {"f": (9,), "P": (n, 3), "F": (n,), "gt": index of the correct candidate}."""
    model = LearnedWeights.from_base(base)
    b0 = model.b.copy()
    mW, vW = np.zeros_like(model.W), np.zeros_like(model.W)
    mb, vb = np.zeros_like(model.b), np.zeros_like(model.b)
    for it in range(1, steps + 1):
        gW, gb = l2 * model.W, l2 * (model.b - b0)
        for s in samples:
            f, P, F, gt = s["f"], s["P"], s["F"], s["gt"]
            mask = f[0::3] > 0
            w = softmax_masked(model.b + model.W @ f, mask)
            sc = score(w, P, F, s.get("lam", lam)) / temp
            q = np.exp(sc - sc.max())
            q /= q.sum()
            d_sc = q.copy()
            d_sc[gt] -= 1.0
            d_w = (P.T @ d_sc) / temp                      # dL/dw_k
            d_z = w * (d_w - (w * d_w).sum())             # softmax Jacobian
            d_z[~mask] = 0.0
            gW += np.outer(d_z, f) / len(samples)
            gb += d_z / len(samples)
        for p, g, m, v in ((model.W, gW, mW, vW), (model.b, gb, mb, vb)):   # Adam
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            p -= lr * (m / (1 - 0.9 ** it)) / (np.sqrt(v / (1 - 0.999 ** it)) + 1e-8)
    return model


def accuracy(model: LearnedWeights, samples: Sequence[Dict], lam: float = 0.1) -> float:
    if not samples:
        return float("nan")
    ok = 0
    for s in samples:
        w = model.weights(s["f"])
        ok += int(np.argmax(score(w, s["P"], s["F"], s.get("lam", lam))) == s["gt"])
    return ok / len(samples)


def samples_from_trials(rows: List[Dict]) -> List[Dict]:
    """Turn trials.jsonl rows into training samples (conflict trials have no single right answer)."""
    from canvas_app.fusion.engine import EngineConfig
    cfg = EngineConfig()
    out = []
    for r in rows:
        if r.get("expected", "").startswith("clarify") or not r.get("result"):
            continue
        dec = r["result"]["decision"]
        ranked = dec.get("ranked") or []
        keys = [c["key"] for c in ranked]
        gt_key = r.get("gt_key") or f"mark:{r.get('goal')}"     # live outcomes carry the right answer's key
        if gt_key not in keys or len(ranked) < 2:
            continue
        ev = r["result"]["info"].get("evidence", {})
        present = {k: 1.0 for k in ev}
        quality = {k: v.get("quality", 0.0) for k, v in ev.items()}
        conf = {k: max((v.get("tgt") or {0: 0.0}).values()) for k, v in ev.items()}
        P = np.array([[c["p"].get(k, 0.0) for k in MODS] for c in ranked])
        F = np.array([c.get("friction", 0.0) for c in ranked])
        lam = np.array([cfg.tier(c.get("command"))[1] for c in ranked])     # lambda_c per candidate
        out.append({"f": features_from(present, quality, conf), "P": P, "F": F, "lam": lam,
                    "gt": keys.index(gt_key),
                    "participant": r.get("participant") or r.get("_participant", "?"),
                    "noise": r.get("noise"), "spacing": r.get("spacing")})
    return out
