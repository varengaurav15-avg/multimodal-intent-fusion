"""Pretrain the gesture backbones on HaGRIDv2 hand landmarks (annotations only, no images).

HaGRIDv2 annotation files are JSON, one per gesture class, keyed by image id. Each entry
has per-hand `labels` and `hand_landmarks` (21 [x, y] points, auto-annotated by MediaPipe)
plus a `user_id`. We use every hand that has landmarks as one still training example.

Why: HaGRIDv2 covers tens of thousands of different people, so a backbone that has learned
hand SHAPES from it (fist, peace, point, palm...) generalises to new users far better than
one trained only on our 6-8 participants. Our own clips then teach the MOTION part
(swipes, loops, waves) during fine-tuning (train.py --init).

Usage:
    1. Download the HaGRIDv2 annotations archive (see https://github.com/hukenovs/hagrid)
       and unzip it, e.g. to data/hagrid/annotations
    2. python -m canvas_app.learning.pretrain_hagrid --ann data/hagrid/annotations --model all
       -> models/pretrained/<model>_hagrid.pt

Notes:
  * Each still pose is repeated over 32 frames with zero motion, so the input format is the
    same as for our clips.
  * Image sizes vary in HaGRID, so the true aspect ratio is unknown; a wide random x/y
    stretch is applied so the backbone does not depend on it.
  * Handedness is not reliably annotated for every hand, so the handedness channel is
    randomised here; fine-tuning on our clips (where it is known) teaches its meaning.
  * Licence: HaGRID uses a variant of CC BY-SA 4.0. Cite it in the report.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from canvas_app.learning.features import N_JOINTS, static_features
from canvas_app.learning.models import MODELS, build_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def iter_hands(entry: Dict) -> List[Tuple[str, np.ndarray]]:
    """(label, (21, 2) landmarks) for every hand in one annotation entry that has landmarks."""
    labels = entry.get("labels") or []
    marks = entry.get("hand_landmarks") or entry.get("landmarks") or []
    out = []
    for label, pts in zip(labels, marks):
        if not pts or len(pts) != N_JOINTS:
            continue
        arr = np.asarray(pts, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] < 2 or np.isnan(arr).any():
            continue
        out.append((str(label), arr[:, :2]))
    return out


def load_hagrid(ann_dir: Path, max_per_class: int, seed: int = 0) -> Tuple[np.ndarray, np.ndarray, List[str], np.ndarray]:
    """Read every *.json under ann_dir. Returns features, label ids, class names, user ids."""
    rng = random.Random(seed)
    per_class: Dict[str, List[Tuple[np.ndarray, str]]] = defaultdict(list)
    # skip notebook checkpoint copies shipped inside the archive (they would duplicate data)
    files = sorted(f for f in Path(ann_dir).rglob("*.json") if ".ipynb_checkpoints" not in f.parts)
    if not files:
        raise SystemExit(f"No HaGRID annotation .json files under {ann_dir}")
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        for entry in data.values():
            for label, pts in iter_hands(entry):
                per_class[label].append((pts, str(entry.get("user_id", "?"))))
    classes = sorted(per_class)
    feats, ys, users = [], [], []
    for ci, name in enumerate(classes):
        items = per_class[name]
        rng.shuffle(items)
        for pts, user in items[:max_per_class]:
            side = "Right" if rng.random() < 0.5 else "Left"
            feats.append(static_features(pts, side, aspect=1.0))
            ys.append(ci)
            users.append(user)
    print(f"HaGRID: {len(feats)} hands, {len(classes)} classes, {len(set(users))} people, from {len(files)} files")
    return np.stack(feats), np.array(ys), classes, np.array(users)


def stretch(x: torch.Tensor) -> torch.Tensor:
    """Random per-sample x/y stretch and rotation (aspect ratio unknown in HaGRID)."""
    b = x.shape[0]
    sx = torch.empty(b, 1, 1, 1).uniform_(0.6, 1.6)
    ang = torch.empty(b, 1, 1).uniform_(-0.35, 0.35)
    c, s = torch.cos(ang), torch.sin(ang)
    out = x.clone()
    for lo in (0, 2):
        px, py = out[..., lo] * sx[..., 0], out[..., lo + 1]
        out[..., lo] = px * c - py * s
        out[..., lo + 1] = px * s + py * c
    return out + 0.02 * torch.randn_like(out) * (torch.arange(5) < 4).float()


def pretrain(name: str, x: np.ndarray, y: np.ndarray, users: np.ndarray, num_classes: int,
             epochs: int, out_path: Path, seed: int = 0) -> Dict[str, float]:
    torch.manual_seed(seed)
    # Hold out 5% of PEOPLE (not images) to check the backbone generalises to new users.
    uniq = np.unique(users)
    rng = np.random.default_rng(seed)
    held = set(rng.choice(uniq, size=max(1, len(uniq) // 20), replace=False))
    val_mask = np.array([u in held for u in users])
    xt, yt = torch.from_numpy(x[~val_mask]), torch.from_numpy(y[~val_mask])
    xv, yv = torch.from_numpy(x[val_mask]), torch.from_numpy(y[val_mask])
    from canvas_app.learning.train import DEVICE
    model = build_model(name, num_classes).to(DEVICE)
    loader = DataLoader(TensorDataset(xt, yt), batch_size=256, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * len(loader))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    for epoch in range(epochs):
        model.train()
        t0 = time.time()
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(stretch(xb).to(DEVICE)), yb.to(DEVICE))
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(xv[i:i + 1024].to(DEVICE)).argmax(1).cpu()
                              for i in range(0, len(xv), 1024)]) if len(xv) else yv
        acc = float((pred == yv).float().mean()) if len(xv) else float("nan")
        print(f"  {name} epoch {epoch + 1}/{epochs}: held-out-people accuracy {acc:.3f} ({time.time() - t0:.0f}s, {DEVICE})")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out_path)
    return {"model": name, "heldout_people_accuracy": acc, "train_hands": int(len(xt)),
            "heldout_hands": int(len(xv))}


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ann", type=Path, required=True, help="folder with HaGRIDv2 annotation .json files")
    p.add_argument("--model", default="all", choices=sorted(MODELS) + ["all"])
    p.add_argument("--max-per-class", type=int, default=3000)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "models" / "pretrained")
    a = p.parse_args(argv)
    x, y, classes, users = load_hagrid(a.ann, a.max_per_class)
    report = {"classes": classes, "results": []}
    for name in (sorted(MODELS) if a.model == "all" else [a.model]):
        report["results"].append(pretrain(name, x, y, users, len(classes), a.epochs, a.out / f"{name}_hagrid.pt"))
    (a.out / "hagrid_pretrain.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved backbones to {a.out}")


if __name__ == "__main__":
    main()
    from canvas_app.common.process import exit_after_gpu_run
    exit_after_gpu_run()
