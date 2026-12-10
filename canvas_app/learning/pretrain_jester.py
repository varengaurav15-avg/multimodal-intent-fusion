"""Stage 2 of pre-training: teach the backbones MOTION on Jester clips (~1,300 different people).

    python -m canvas_app.learning.pretrain_jester --model all
      init from models/pretrained/<model>_hagrid.pt when it exists (stage 1: hand SHAPES)
      writes   models/pretrained/<model>_jester.pt  (use with train.py --init)

Curriculum: HaGRID (static shapes, tens of thousands of people) -> Jester (swipe motion,
~1,300 people) -> our own clips (all 9 gestures, our setting). Jester's own validation split
is the check here; the real test is still leave-one-person-out on our participants in train.py.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

from canvas_app.common.vocabulary import ALL_CLASSES
from canvas_app.learning.dataset import load_clips
from canvas_app.learning.models import MODELS
from canvas_app.learning.train import DEVICE, TrainConfig, _logits, cap_per_class, train_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="all", choices=sorted(MODELS) + ["all"])
    p.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "clips_jester")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "models" / "pretrained")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--cap", type=int, default=6000, help="max clips per class (none is the largest)")
    a = p.parse_args(argv)
    train, sk1 = load_clips(a.data / "train")
    val, sk2 = load_clips(a.data / "val")
    train = cap_per_class(train, a.cap)
    print(f"Jester clips: train {len(train)}, val {len(val)} (skipped {len(sk1) + len(sk2)}); device {DEVICE}")
    for k in sorted({c.label for c in train}):
        print(f"  {ALL_CLASSES[k]:<12} train {sum(c.label == k for c in train):6d}  val {sum(c.label == k for c in val):5d}")
    cfg = TrainConfig(epochs=a.epochs, batch_size=256, lr=2e-3, patience=6)
    report = []
    for name in sorted(MODELS) if a.model == "all" else [a.model]:
        init = a.out / f"{name}_hagrid.pt"
        init = init if init.is_file() else None
        print(f"\n=== {name} (init: {init.name if init else 'scratch'}) ===")
        t0 = time.time()
        model = train_model(name, train, val, cfg, init=init)
        y = np.array([c.label for c in val])
        pred = _logits(model, val).argmax(1).numpy()
        acc = float((pred == y).mean()) if len(y) else float("nan")
        per = {ALL_CLASSES[k]: round(float((pred[y == k] == k).mean()), 3) for k in sorted(set(y))}
        import torch
        a.out.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, a.out / f"{name}_jester.pt")
        print(f"  Jester val accuracy {acc:.3f}  per class {per}  ({(time.time() - t0) / 60:.1f} min)")
        report.append({"model": name, "init": str(init) if init else None, "val_accuracy": acc,
                       "per_class": per, "minutes": round((time.time() - t0) / 60, 1)})
    (a.out / "jester_pretrain.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved backbones to {a.out}  -> next: train.py --init models/pretrained/{{model}}_jester.pt")


if __name__ == "__main__":
    main()
    from canvas_app.common.process import exit_after_gpu_run
    exit_after_gpu_run()
