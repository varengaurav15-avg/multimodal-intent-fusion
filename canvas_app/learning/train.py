"""Train and evaluate the gesture recognisers, always on people the model has never seen.

Examples (from the project folder):
    python -m canvas_app.learning.train --model all                  # compare all 4, LOPO
    python -m canvas_app.learning.train --model cnn --final          # train the deployed model
    python -m canvas_app.learning.train --model cnn --init models/pretrained/cnn_hagrid.pt

Evaluation is leave-one-person-out (LOPO): for each participant P, train on everyone else
and test on P. Inside each fold one training participant is held out as validation (with fewer
than 4 participants: 20% of every training person's takes instead, see split_holdout), used to
  1. pick the best epoch (early stopping),
  2. fit a temperature so confidence scores are honest (temperature scaling),
  3. pick the confidence threshold tau: the lowest value that keeps false activations on
     validation 'none' clips at or below --max-far (default 1%).
Nothing from the test participant is used for any of these choices.

Training uses each recording whole AND cut into live-length (1.0 s) windows, because the live
recogniser only ever sees the last 1.0 s (dataset.window_crops; --no-crops turns this off for the
ablation). Validation/calibration use the same mix.

Reported per fold and on average (whole recorded clips of the test person):
  accuracy, macro_f1      plain classification (argmax), all 9 classes
  false_activation_rate   'none' clips that would have fired a command (conf >= tau)
  command_recall          gesture clips accepted AND correct (conf >= tau)
  wrong_command_rate      gesture clips accepted but WRONG (the dangerous error)
  ece                     calibration error of the confidence scores (lower is better)
and replayed frame by frame through the live recogniser (learning/live_eval.py):
  live_recall, live_wrong, live_miss, live_false_fire, live_score
  personal_*              the same after the in-app quick setup (2 takes per gesture build the
                          person's prototypes; scored on their remaining takes)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from canvas_app.common.vocabulary import ALL_CLASSES, NON_COMMAND
from canvas_app.learning import augment as augment_module
from canvas_app.learning.dataset import Clip, ClipDataset, class_weights, load_clips, summary
from canvas_app.learning.features import N_CHANNELS, N_JOINTS, T_FRAMES
from canvas_app.learning.models import MODELS, GestureModel, build_model, count_parameters

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def pick_device(name: str = "auto") -> torch.device:
    """GPU when available (RTX 4070 on the demo laptop), else CPU. Set CANVAS_DEVICE=cpu to force."""
    import os
    name = os.environ.get("CANVAS_DEVICE", name)
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


DEVICE = pick_device()
NONE_IDX = ALL_CLASSES.index(NON_COMMAND)
NUM_CLASSES = len(ALL_CLASSES)


@dataclass
class TrainConfig:
    epochs: int = 60
    batch_size: int = 64
    lr: float = 2e-3
    weight_decay: float = 1e-2
    label_smoothing: float = 0.05
    patience: int = 15
    max_far: float = 0.01
    seed: int = 0
    crops: bool = True          # train on live-length windows as well as whole clips


# ------------------------------------------------------------------ training
def _logits(model: nn.Module, clips: Sequence[Clip]) -> torch.Tensor:
    """Logits on the CPU (calibration and metrics run there), computed on the model's device."""
    model.eval()
    dev = next(model.parameters()).device
    with torch.no_grad():
        x = torch.from_numpy(np.stack([c.features for c in clips]))
        return torch.cat([model(x[i:i + 1024].to(dev)).float().cpu() for i in range(0, len(x), 1024)])


def train_model(name: str, train: Sequence[Clip], val: Sequence[Clip], cfg: TrainConfig,
                init: Optional[Path] = None, verbose: bool = True) -> GestureModel:
    torch.manual_seed(cfg.seed)
    model = build_model(name, NUM_CLASSES)
    if init is not None:
        load_backbone(model, init)
    model.to(DEVICE)
    loader = DataLoader(ClipDataset(train, train=True, seed=cfg.seed), batch_size=cfg.batch_size,
                        shuffle=True, drop_last=len(train) > cfg.batch_size)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(train, NUM_CLASSES).to(DEVICE),
                                  label_smoothing=cfg.label_smoothing)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * len(loader))
    val_y = torch.tensor([c.label for c in val])
    best_loss, best_state, bad = math.inf, None, 0
    for epoch in range(cfg.epochs):
        model.train()
        for x, y in loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        v_loss = nn.functional.cross_entropy(_logits(model, val), val_y).item() if val else 0.0
        if v_loss < best_loss - 1e-4:
            best_loss, bad = v_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if verbose and (epoch % 10 == 0 or epoch == cfg.epochs - 1):
            print(f"    epoch {epoch:3d}  val loss {v_loss:.3f}")
        if val and bad >= cfg.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def load_backbone(model: GestureModel, path: Path) -> None:
    """Copy pretrained weights into the model, skipping the classifier head."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    own = model.state_dict()
    keep = {k: v for k, v in state.items() if not k.startswith("head.") and k in own and own[k].shape == v.shape}
    model.load_state_dict(keep, strict=False)
    print(f"    loaded {len(keep)} pretrained tensors from {path.name}")


# ------------------------------------------------------------------ calibration
def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Temperature scaling: one scalar T so softmax(logits / T) gives honest confidences."""
    if len(labels) == 0:
        return 1.0
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().clamp(0.05, 20.0))


def choose_threshold(probs: np.ndarray, labels: np.ndarray, max_far: float) -> float:
    """Lowest tau whose false activation rate on 'none' clips is <= max_far."""
    none = labels == NONE_IDX
    if not none.any():
        return 0.9
    pred = probs.argmax(1)
    conf = probs.max(1)
    fired_conf = np.where(pred[none] != NONE_IDX, conf[none], 0.0)  # conf of a wrongly fired command
    for tau in np.round(np.arange(0.30, 0.995, 0.005), 3):
        if (fired_conf >= tau).mean() <= max_far:
            return float(tau)
    return 0.995


# ------------------------------------------------------------------ metrics
def metrics(probs: np.ndarray, labels: np.ndarray, tau: float) -> Dict[str, object]:
    pred, conf = probs.argmax(1), probs.max(1)
    acc = float((pred == labels).mean())
    f1s = []
    for k in range(NUM_CLASSES):
        tp = ((pred == k) & (labels == k)).sum()
        fp = ((pred == k) & (labels != k)).sum()
        fn = ((pred != k) & (labels == k)).sum()
        if tp + fp + fn > 0:
            f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    fires = (pred != NONE_IDX) & (conf >= tau)
    none, cmd = labels == NONE_IDX, labels != NONE_IDX
    out = {
        "accuracy": acc,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "false_activation_rate": float(fires[none].mean()) if none.any() else float("nan"),
        "command_recall": float((fires & (pred == labels))[cmd].mean()) if cmd.any() else float("nan"),
        "wrong_command_rate": float((fires & (pred != labels))[cmd].mean()) if cmd.any() else float("nan"),
        "ece": expected_calibration_error(probs, labels),
        "n": int(len(labels)),
    }
    return out


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    ece = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            ece += m.mean() * abs((pred[m] == labels[m]).mean() - conf[m].mean())
    return float(ece)


def confusion(probs: np.ndarray, labels: np.ndarray) -> List[List[int]]:
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for t, p in zip(labels, probs.argmax(1)):
        cm[t, p] += 1
    return cm.tolist()


def _probs(model: nn.Module, clips: Sequence[Clip], temperature: float) -> np.ndarray:
    return torch.softmax(_logits(model, clips) / temperature, dim=1).numpy()


def calibrate(model: nn.Module, val: Sequence[Clip], max_far: float) -> Tuple[float, float]:
    y = torch.tensor([c.label for c in val])
    temperature = fit_temperature(_logits(model, val), y)
    tau = choose_threshold(_probs(model, val, temperature), y.numpy(), max_far)
    return temperature, tau


# ------------------------------------------------------------------ validation split
# With few participants a whole held-out validation person leaves too little to train on (3 people:
# each fold would learn from ONE person). Below this many people, validation is instead a share of
# every training person's takes.
VAL_PERSON_MIN_USERS = 4
HOLDOUT_FRACTION = 0.2


def take_group(c: Clip) -> str:
    """Clips that must stay on the same side of a split: a take and its live-length crops; for
    'none', windows sliced from the same recording session (neighbours overlap in time)."""
    parent = c.path.split("@")[0]
    if ALL_CLASSES[c.label] != NON_COMMAND:
        return parent
    p = Path(parent)
    m = re.match(r"^(P\d+_S\d+_\d{8}_\d{4})", p.stem)     # imported teammate data: per minute
    if m:
        return str(p.parent / m.group(1))
    return str(p.parent / re.sub(r"_\d+$", "", p.stem))    # our 'none' sessions: <stamp>_<hand>_NNN


def split_holdout(clips: Sequence[Clip], fraction: float = HOLDOUT_FRACTION,
                  seed: int = 0) -> Tuple[List[Clip], List[Clip]]:
    """(train, val): `fraction` of every person's take groups per class goes to validation
    (at least one group when the person has 3 or more for that class)."""
    rng = np.random.default_rng(seed)
    groups: Dict[Tuple[str, int], set] = {}
    for c in clips:
        groups.setdefault((c.user, c.label), set()).add(take_group(c))
    held: set = set()
    for key in sorted(groups):
        names = sorted(groups[key])
        if len(names) < 3:
            continue
        rng.shuffle(names)
        held.update(names[:max(1, int(round(fraction * len(names))))])
    train = [c for c in clips if take_group(c) not in held]
    val = [c for c in clips if take_group(c) in held]
    return train, val


# ------------------------------------------------------------------ LOPO
def lopo(name: str, clips: Sequence[Clip], cfg: TrainConfig, init: Optional[Path] = None,
         extra: Sequence[Clip] = ()) -> Dict:
    """Leave-one-person-out over OUR participants. `extra` clips (e.g. Jester) are added to the
    training split of every fold only, never to validation or test."""
    users = sorted({c.user for c in clips})
    if len(users) < 3:
        raise SystemExit("Leave-one-person-out needs clips from at least 3 participants.")
    folds = []
    all_probs, all_labels = [], []
    for i, test_user in enumerate(users):
        rest = [u for u in users if u != test_user]
        if len(users) >= VAL_PERSON_MIN_USERS:
            val_user = rest[i % len(rest)]
            train = [c for c in clips if c.user not in (test_user, val_user) and (cfg.crops or not c.crop)]
            val = [c for c in clips if c.user == val_user]
        else:
            val_user = f"{int(HOLDOUT_FRACTION * 100)}% of {'+'.join(rest)}"
            train, val = split_holdout([c for c in clips if c.user != test_user], seed=cfg.seed + i)
            train = [c for c in train if cfg.crops or not c.crop]
        train += list(extra)
        test = [c for c in clips if c.user == test_user and not c.crop]
        print(f"  fold {i + 1}/{len(users)}: test={test_user} val={val_user} train={len(train)} clips")
        t0 = time.time()
        model = train_model(name, train, val, cfg, init=init, verbose=False)
        temperature, tau = calibrate(model, val, cfg.max_far)
        probs = _probs(model, test, temperature)
        labels = np.array([c.label for c in test])
        m = metrics(probs, labels, tau)
        m.update(live_scores(model, test, temperature, tau))
        m.update(test_user=test_user, val_user=val_user, temperature=temperature, tau=tau,
                 train_seconds=round(time.time() - t0, 1))
        folds.append(m)
        all_probs.append(probs)
        all_labels.append(labels)
        print(f"    acc {m['accuracy']:.3f}  FAR {m['false_activation_rate']:.3f}  "
              f"wrong {m['wrong_command_rate']:.3f}  | live: recall {m.get('live_recall', float('nan')):.3f}  "
              f"wrong {m.get('live_wrong', float('nan')):.3f}  false fire {m.get('live_false_fire', float('nan')):.3f}  "
              f"| after setup: recall {m.get('personal_live_recall', float('nan')):.3f}  tau {tau:.2f}")
    keys = ["accuracy", "macro_f1", "false_activation_rate", "command_recall", "wrong_command_rate", "ece"]
    keys += [k for k in LIVE_KEYS if any(k in f for f in folds)]
    mean = {k: float(np.nanmean([f.get(k, np.nan) for f in folds])) for k in keys}
    std = {k: float(np.nanstd([f.get(k, np.nan) for f in folds])) for k in keys}
    pooled_p, pooled_y = np.concatenate(all_probs), np.concatenate(all_labels)
    floor, at_floor = best_tau_floor(folds)
    if at_floor:
        print(f"  best confidence floor for strangers: {floor:.2f}  -> live recall {at_floor['live_recall']:.3f}  "
              f"wrong {at_floor['live_wrong']:.3f}  false fire {at_floor['live_false_fire']:.3f}  "
              f"score {at_floor['live_score']:.3f}")
    return {"model": name, "parameters": count_parameters(build_model(name, NUM_CLASSES)),
            "pretrained_from": str(init) if init else None, "extra_clips": len(extra), "config": cfg.__dict__,
            "mean": mean, "std": std, "folds": folds, "tau_floor": floor, "at_tau_floor": at_floor,
            "confusion_pooled": confusion(pooled_p, pooled_y), "classes": ALL_CLASSES}


# tau is calibrated on validation takes of people the model trained on, so for a stranger it tends
# to be too low (more false fires). Each fold also replays its held-out person with tau raised to
# these floors; the floor that scores best across held-out people is used for the final model.
TAU_FLOORS = (0.0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.98)


def best_tau_floor(folds: Sequence[Dict]) -> Tuple[float, Dict[str, float]]:
    """(floor, mean live metrics at it): highest mean live_score over folds; ties go to the higher floor."""
    best: Tuple[float, Dict[str, float]] = (0.0, {})
    best_score = -math.inf
    for floor in TAU_FLOORS:
        rows = [f["live_sweep"][f"{floor:.2f}"] for f in folds if "live_sweep" in f]
        if not rows:
            continue
        mean = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
        if mean["live_score"] >= best_score - 1e-9:
            best, best_score = (floor, mean), mean["live_score"]
    return best


LIVE_KEYS = ["live_recall", "live_wrong", "live_miss", "live_false_fire", "live_score",
             "personal_live_recall", "personal_live_wrong", "personal_live_false_fire", "personal_live_score"]


def live_scores(model: GestureModel, test: Sequence[Clip], temperature: float, tau: float) -> Dict:
    """Replay the test person's takes through the live recogniser, without and with quick setup."""
    from canvas_app.learning import live_eval
    from canvas_app.learning.recognizer import GestureRecognizer
    raws = [c.raw for c in test if c.raw is not None]
    if not raws:
        return {}
    batch = live_eval.torch_batch_runner(model)
    rec = GestureRecognizer.from_runner(live_eval.single_runner(batch), ALL_CLASSES, temperature, tau)
    outputs = live_eval.record_outputs(rec, raws, batch)    # model run once, reused for every tau
    out = dict(live_eval.live_metrics(rec, raws, batch, outputs))
    sweep = {}
    for floor in TAU_FLOORS:                 # the same replay with a raised confidence floor
        rec.tau = max(tau, floor)
        sm = live_eval.live_metrics(rec, raws, batch, outputs)
        sweep[f"{floor:.2f}"] = {k: sm[k] for k in ("live_recall", "live_wrong", "live_false_fire", "live_score")}
    rec.tau = tau
    out["live_sweep"] = sweep
    setup, rest = live_eval.personal_split(test)
    protos = live_eval.prototypes_from(rec, setup) if setup else None
    rest_raws = [c.raw for c in rest if c.raw is not None]
    if protos is not None and rest_raws:
        rec.set_prototypes(protos)
        pm = live_eval.live_metrics(rec, rest_raws, batch)
        out.update({f"personal_{k}": v for k, v in pm.items()})
    return out


# ------------------------------------------------------------------ final model + export
class _WithEmbedding(nn.Module):
    """Export wrapper: returns (logits, L2-normalised backbone embedding)."""

    def __init__(self, model: GestureModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor):
        feats = self.model.backbone(x)
        return self.model.head(feats), nn.functional.normalize(feats, dim=1)


def export_onnx(model: GestureModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    dummy = torch.zeros(1, T_FRAMES, N_JOINTS, N_CHANNELS)
    # .eval() on the wrapper: export restores the wrapper's train/eval flag on every submodule
    # afterwards, and a fresh wrapper starts in training mode (dropout would switch back on).
    torch.onnx.export(_WithEmbedding(model).eval(), (dummy,), str(path), input_names=["x"],
                      output_names=["logits", "embedding"],
                      dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}, "embedding": {0: "batch"}},
                      opset_version=17, dynamo=False)


def train_final(name: str, clips: Sequence[Clip], cfg: TrainConfig, out_dir: Path,
                init: Optional[Path] = None, extra: Sequence[Clip] = (), tau_floor: float = 0.0) -> Dict:
    users = sorted({c.user for c in clips})
    if len(users) >= VAL_PERSON_MIN_USERS:
        val_user = users[-1]
        train = [c for c in clips if c.user != val_user and (cfg.crops or not c.crop)]
        val = [c for c in clips if c.user == val_user]
        print(f"  final model: train on {len(users) - 1} users, calibrate on {val_user}")
    else:
        val_user = f"{int(HOLDOUT_FRACTION * 100)}% of every user's takes"
        train, val = split_holdout(clips, seed=cfg.seed)
        train = [c for c in train if cfg.crops or not c.crop]
        print(f"  final model: train on {len(users)} users, calibrate on {val_user}")
    train += list(extra)
    model = train_model(name, train, val, cfg, init=init)
    temperature, tau = calibrate(model, val, cfg.max_far)
    calibrated_tau, tau = tau, max(tau, tau_floor)
    return save_model(name, model, temperature, tau, out_dir, {
        "trained_users": users, "calibration_user": val_user, "max_far": cfg.max_far,
        "calibrated_tau": calibrated_tau, "tau_floor": tau_floor,
        "extra_clips": len(extra), "crops": cfg.crops, "pretrained_from": str(init) if init else None})


def save_model(name: str, model: GestureModel, temperature: float, tau: float, out_dir: Path,
               info: Dict) -> Dict:
    """Write <name>.pt, <name>.onnx and <name>.json (what the live recogniser loads)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out_dir / f"{name}.pt")
    export_onnx(model, out_dir / f"{name}.onnx")
    meta = {"model": name, "classes": ALL_CLASSES, "temperature": temperature, "tau": tau,
            "input_shape": [T_FRAMES, N_JOINTS, N_CHANNELS]} | info | {
            "device": str(DEVICE), "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  saved {out_dir / (name + '.onnx')}  (temperature {temperature:.2f}, tau {tau:.2f})")
    return meta


def extra_specs(specs: Sequence[str], default_cap: int) -> List[Tuple[Path, int]]:
    """'folder' or 'folder:N' (N = max clips per class from that folder) -> [(folder, cap)]."""
    out = []
    for spec in specs:
        head, _, tail = str(spec).rpartition(":")
        out.append((Path(head), int(tail)) if head and tail.isdigit() else (Path(spec), default_cap))
    return out


def cap_per_class(clips: Sequence[Clip], cap: int, seed: int = 0) -> List[Clip]:
    rng = np.random.default_rng(seed)
    out: List[Clip] = []
    for k in sorted({c.label for c in clips}):
        group = [c for c in clips if c.label == k]
        idx = rng.permutation(len(group))[:cap]
        out.extend(group[i] for i in idx)
    return out


def print_table(results: List[Dict]) -> None:
    print("\nLeave-one-person-out results (mean ± std over participants)")
    print("  whole clips: acc, false act., wrong cmd | live replay: recall, wrong, false fire | "
          "live recall after 2-take setup")
    print(f"{'model':<22}{'acc':>12}{'false act.':>12}{'wrong cmd':>12}{'live rec.':>12}{'live wrong':>12}"
          f"{'live f.fire':>12}{'setup rec.':>12}")
    for r in results:
        m, s = r["mean"], r["std"]
        cell = lambda k: f"{m[k]:.3f}±{s[k]:.2f}" if k in m else "-"  # noqa: E731
        label = r["model"] + r.get("recipe", {}).get("tag", "")
        print(f"{label:<22}{cell('accuracy'):>12}{cell('false_activation_rate'):>12}"
              f"{cell('wrong_command_rate'):>12}{cell('live_recall'):>12}{cell('live_wrong'):>12}"
              f"{cell('live_false_fire'):>12}{cell('personal_live_recall'):>12}")


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="all", choices=sorted(MODELS) + ["all"])
    p.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "clips")
    p.add_argument("--results", type=Path, default=PROJECT_ROOT / "results" / "gesture")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "models" / "gesture")
    p.add_argument("--init", type=Path, default=None,
                   help="pretrained weights (.pt) for the backbone; use {model} as a placeholder")
    p.add_argument("--final", action="store_true", help="train the deployable model instead of LOPO")
    p.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    p.add_argument("--max-far", type=float, default=TrainConfig.max_far)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0, help="CPU threads for PyTorch (0 = default)")
    p.add_argument("--extra", nargs="*", default=None,
                   help="extra clip folders added to TRAINING only, each optionally with its own cap per "
                        "class: data/clips_jester/train:400 data/clips_hagrid:1500")
    p.add_argument("--extra-cap", type=int, default=1500, help="max extra clips per class (folders without :N)")
    p.add_argument("--tau-floor", type=float, default=0.0,
                   help="final model: minimum confidence threshold (select_best passes the LOPO-best floor)")
    p.add_argument("--aug-basic", action="store_true",
                   help="old augmentation only (no finger lengths / foreshortening / wander): ablation")
    p.add_argument("--tag", default="", help="suffix for result files (ablations)")
    p.add_argument("--no-crops", action="store_true",
                   help="train on whole clips only (ablation; default adds live-length 1.0 s windows)")
    a = p.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.aug_basic:
        augment_module.STRANGER = False     # DataLoader runs in this process (no workers), so this holds

    # crops are always loaded (validation/calibration should look like live input); --no-crops
    # only removes them from TRAINING. Raw landmarks are kept for the live replay scoring.
    clips, skipped = load_clips(a.data, crops=True, keep_raw=not a.final)
    print(summary(clips))
    if skipped:
        print(f"Skipped {len(skipped)} files, e.g. {skipped[0]}")
    if not clips:
        raise SystemExit(f"No clips found under {a.data}")
    cfg = TrainConfig(epochs=a.epochs, max_far=a.max_far, seed=a.seed, crops=not a.no_crops)
    extra: List[Clip] = []
    for folder, cap in extra_specs(a.extra or [], a.extra_cap):
        got = cap_per_class(load_clips(folder)[0], cap, a.seed)
        print(f"Extra training clips from {folder}: {len(got)} (max {cap} per class)")
        extra += got
    print(f"Device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
    names = sorted(MODELS) if a.model == "all" else [a.model]
    results = []
    for name in names:
        init = Path(str(a.init).format(model=name)) if a.init else None
        print(f"\n=== {name} ===")
        if a.final:
            train_final(name, clips, cfg, a.out, init, extra, a.tau_floor)
            continue
        r = lopo(name, clips, cfg, init, extra)
        a.results.mkdir(parents=True, exist_ok=True)
        tag = a.tag or (("_pretrained" if init else "") + ("_extra" if extra else ""))
        # everything select_best needs to re-train this exact recipe as the final model
        r["recipe"] = {"tag": tag, "init": str(a.init) if a.init else None,
                       "extra": (a.extra if len(a.extra) > 1 else a.extra[0]) if a.extra else None,
                       "extra_cap": a.extra_cap, "aug_basic": a.aug_basic,
                       "crops": cfg.crops, "epochs": a.epochs}
        (a.results / f"{name}{tag}_lopo.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
        results.append(r)
    if results:
        print_table(results)


if __name__ == "__main__":
    main()
    from canvas_app.common.process import exit_after_gpu_run
    exit_after_gpu_run()
