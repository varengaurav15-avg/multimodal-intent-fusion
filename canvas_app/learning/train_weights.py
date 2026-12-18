"""Train the modality-weight network from conflict-trial logs, with leave-one-participant-out.

    python -m canvas_app.learning.train_weights            (reads data/trials/*/trials.jsonl)

Prints rule-weight accuracy vs learned-weight accuracy for each held-out participant, then
fits on everyone and saves models/fusion/weights.json (the runtime loads it automatically).
If learned weights are not better on held-out people, it says so and does NOT save.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from canvas_app.fusion.engine import EngineConfig
from canvas_app.fusion.learned_weights import (DEFAULT_PATH, LearnedWeights, accuracy, fit,
                                               samples_from_trials)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_rows(root: Path) -> List[Dict]:
    rows = []
    for f in sorted(root.glob("*/trials.jsonl")):
        participant = f.parent.name.split("_")[0]
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                r["_participant"] = participant
                rows.append(r)
    return rows


def load_live(path: Path) -> List[Dict]:
    rows = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue                      # a line cut off by a crash: skip it
            if r.get("gt_key") and r.get("result"):
                r["_participant"] = r.get("participant", "live")
                rows.append(r)
    except OSError:
        pass
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", default=str(PROJECT_ROOT / "data" / "trials"))
    ap.add_argument("--force", action="store_true", help="save even if not better on held-out people")
    ap.add_argument("--live", nargs="?", const=str(PROJECT_ROOT / "data" / "learned" / "outcomes.jsonl"),
                    default=None, help="also learn from decisions in use with a known right answer "
                                       "(selflearn/tracker.py; default file data/learned/outcomes.jsonl)")
    args = ap.parse_args()
    cfg = EngineConfig()
    rows = load_rows(Path(args.trials))
    if args.live:
        live = load_live(Path(args.live))
        print(f"{len(live)} decisions from use with a known right answer")
        rows += live
    samples = samples_from_trials(rows)
    people = sorted({s["participant"] for s in samples})
    print(f"{len(samples)} usable trials from {len(people)} participants: {people}")
    if len(samples) < 20:
        raise SystemExit("Need at least ~20 usable (non-conflict) trials. Run more trials first.")
    rule = LearnedWeights.from_base(cfg.base_weights)
    rows, wins = [], []
    for p in people if len(people) > 1 else []:
        tr = [s for s in samples if s["participant"] != p]
        te = [s for s in samples if s["participant"] == p]
        m = fit(tr, cfg.base_weights, lam=cfg.lam)
        a_rule, a_learn = accuracy(rule, te, cfg.lam), accuracy(m, te, cfg.lam)
        rows.append((p, len(te), a_rule, a_learn))
        wins.append(a_learn - a_rule)
    if rows:
        print(f"\n{'held out':<10}{'n':>5}{'rule w':>10}{'learned w':>11}")
        for p, n, a, b in rows:
            print(f"{p:<10}{n:>5}{a:>10.3f}{b:>11.3f}")
        print(f"{'mean':<10}{'':>5}{np.mean([r[2] for r in rows]):>10.3f}{np.mean([r[3] for r in rows]):>11.3f}")
    final = fit(samples, cfg.base_weights, lam=cfg.lam)
    final.meta = {"n_trials": len(samples), "participants": people,
                  "lopo": [{"participant": p, "n": n, "rule": a, "learned": b} for p, n, a, b in rows]}
    better = (np.mean(wins) > 0) if wins else False
    if better or args.force:
        final.save(DEFAULT_PATH)
        print(f"\nSaved {DEFAULT_PATH}")
    else:
        print("\nLearned weights were not better on held-out people: keeping the rule weights "
              "(use --force to save anyway). That is a valid result for the report.")
    ex = {"quiet, all inputs": (1, 0.9, 0.9, 1, 1.0, 0.95, 1, 0.8, 0.6),
          "noisy room": (1, 0.25, 0.9, 1, 1.0, 0.95, 1, 0.8, 0.6),
          "no pointing": (1, 0.9, 0.9, 0, 0, 0, 1, 0.8, 0.6)}
    print("\nWeights the network gives (voice, gesture, gaze):")
    for name, f in ex.items():
        w = final.weights(np.array(f, float))
        print(f"  {name:<18} {w.round(3)}")


if __name__ == "__main__":
    main()
