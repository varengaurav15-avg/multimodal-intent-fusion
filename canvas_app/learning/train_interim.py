"""Interim gesture model while only ONE participant has recorded (so LOPO is not possible yet).

    .venv\\Scripts\\python -m canvas_app.learning.train_interim              # all 4 models, pick the best
    .venv\\Scripts\\python -m canvas_app.learning.train_interim --model cnn

What it does, per model (Jester-pretrained backbone, Jester clips mixed into training, 1.0 s crops):
  1. split the person's TAKES (never windows of one take across splits) 60 / 20 / 20 per class
     into train / calibration / test; 'none' sessions are split in time order (their windows overlap);
  2. train on train (+ Jester), fit temperature + threshold on calibration;
  3. score on test by replaying each take through the real live recogniser (live_eval);
then picks the best model by live score, retrains it on train + test (calibration still held out),
and makes it the active model (models/gesture/active.json, marked "interim").

HONEST LIMIT: these scores are on new takes of the SAME person, not on strangers. They show the
pipeline works and give a usable model for testing; the stranger numbers come from train_all (LOPO)
once >= 3 people have recorded. train_all overwrites active.json when it finishes.
Results: results/gesture/interim.json.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from canvas_app.common.vocabulary import ALL_CLASSES, NON_COMMAND
from canvas_app.learning.dataset import Clip, load_clips

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NONE_IDX = ALL_CLASSES.index(NON_COMMAND)
SPEED_ORDER = ["cnn", "transformer", "gru", "stgcn"]


def split_takes(clips: Sequence[Clip], fractions=(0.6, 0.2, 0.2), seed: int = 0
                ) -> Tuple[List[Clip], List[Clip], List[Clip]]:
    """train / calibration / test, by recording (crops follow their recording)."""
    by_path: Dict[str, List[Clip]] = defaultdict(list)
    for c in clips:
        by_path[c.path].append(c)
    groups: Dict[Tuple[int, str], List[str]] = defaultdict(list)
    for p, cs in by_path.items():
        groups[(cs[0].label, cs[0].handedness)].append(p)
    rng = random.Random(seed)
    parts: Tuple[List[Clip], List[Clip], List[Clip]] = ([], [], [])
    for (label, _), paths in sorted(groups.items()):
        paths = sorted(paths)
        if label != NONE_IDX:
            rng.shuffle(paths)                  # independent takes: random split
        n = len(paths)                          # 'none': windows of one session overlap -> time order
        a = int(round(fractions[0] * n))
        b = a + max(1, int(round(fractions[1] * n))) if n >= 3 else a
        for i, p in enumerate(paths):
            parts[0 if i < a else (1 if i < b else 2)].extend(by_path[p])
    return parts


def main(argv: Optional[List[str]] = None) -> int:
    from canvas_app.learning import train as T
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="all", choices=sorted(T.MODELS) + ["all"])
    p.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "clips")
    p.add_argument("--extra", type=Path, default=PROJECT_ROOT / "data" / "clips_jester" / "train")
    p.add_argument("--extra-cap", type=int, default=400)
    p.add_argument("--init", default=str(PROJECT_ROOT / "models" / "pretrained" / "{model}_jester.pt"))
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "models" / "gesture")
    p.add_argument("--no-activate", action="store_true", help="do not change active.json")
    a = p.parse_args(argv)

    clips, _ = load_clips(a.data, crops=True, keep_raw=True)
    users = sorted({c.user for c in clips})
    if not clips:
        raise SystemExit(f"No clips under {a.data}")
    if len(users) >= 3:
        print("Note: 3+ people have recorded; tools\\train_all.bat (stranger-tested) is the better choice.")
    train, cal, test = split_takes(clips)
    n = lambda cs: sum(not c.crop for c in cs)  # noqa: E731
    print(f"people: {', '.join(users)} | takes train {n(train)} / calibration {n(cal)} / test {n(test)}")
    extra = T.cap_per_class(load_clips(a.extra)[0], a.extra_cap) if a.extra and a.extra.is_dir() else []
    print(f"Jester clips mixed into training: {len(extra)}   device: {T.DEVICE}")
    cfg = T.TrainConfig(epochs=a.epochs)
    test_whole = [c for c in test if not c.crop]

    results = []
    names = sorted(T.MODELS) if a.model == "all" else [a.model]
    for name in names:
        init = Path(a.init.format(model=name))
        init = init if init.is_file() else None
        print(f"\n=== {name} ===")
        model = T.train_model(name, train + extra, cal, cfg, init=init, verbose=False)
        temperature, tau = T.calibrate(model, cal, cfg.max_far)
        m = T.metrics(T._probs(model, test_whole, temperature),
                      np.array([c.label for c in test_whole]), tau)
        m.update(T.live_scores(model, test_whole, temperature, tau))
        m.update(model=name, temperature=temperature, tau=tau)
        results.append(m)
        print(f"  whole-take acc {m['accuracy']:.3f} | live: recall {m.get('live_recall', 0):.3f}  "
              f"wrong {m.get('live_wrong', 0):.3f}  false fire {m.get('live_false_fire', 0):.3f}  "
              f"score {m.get('live_score', 0):.3f}")

    speed = {k: i for i, k in enumerate(SPEED_ORDER)}
    results.sort(key=lambda r: (-round(r.get("live_score", -9), 3), r.get("live_wrong", 1), speed.get(r["model"], 9)))
    best = results[0]
    print(f"\nBest: {best['model']} (live score {best.get('live_score', 0):.3f}). Retraining on train + test ...")
    init = Path(a.init.format(model=best["model"]))
    model = T.train_model(best["model"], train + test + extra, cal, cfg, init=init if init.is_file() else None,
                          verbose=False)
    temperature, tau = T.calibrate(model, cal, cfg.max_far)
    T.save_model(best["model"], model, temperature, tau, a.out, {
        "interim": True, "trained_users": users, "calibration": "20% of takes, same person",
        "extra_clips": len(extra), "crops": True, "max_far": cfg.max_far,
        "pretrained_from": str(init) if init.is_file() else None})
    res_dir = PROJECT_ROOT / "results" / "gesture"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "interim.json").write_text(json.dumps({
        "note": "same-person held-out takes, NOT a stranger test", "people": users,
        "takes": {"train": n(train), "calibration": n(cal), "test": n(test)}, "extra_clips": len(extra),
        "results": results, "chosen": best["model"]}, indent=2, default=str), encoding="utf-8")
    if not a.no_activate:
        (a.out / "active.json").write_text(json.dumps({"name": best["model"], "interim": True}, indent=2),
                                           encoding="utf-8")
        print(f"Active gesture model: {best['model']} (interim; train_all replaces it later)")
    print(f"\n{'model':<13}{'acc':>8}{'live rec.':>11}{'live wrong':>11}{'false fire':>11}{'score':>8}"
          f"{'setup rec.':>11}")
    for r in results:
        print(f"{r['model']:<13}{r['accuracy']:>8.3f}{r.get('live_recall', 0):>11.3f}{r.get('live_wrong', 0):>11.3f}"
              f"{r.get('live_false_fire', 0):>11.3f}{r.get('live_score', 0):>8.3f}"
              f"{r.get('personal_live_recall', float('nan')):>11.3f}")
    return 0


if __name__ == "__main__":
    code = main()
    from canvas_app.common.process import exit_after_gpu_run
    exit_after_gpu_run(code)
