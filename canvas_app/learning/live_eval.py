"""Score a gesture model the way the live system runs it, not just on whole recorded clips.

Whole-clip accuracy flatters a model: live, the recogniser sees a sliding 1.0 s window, needs
3 confident frames in a row and must not fire on idle hands. Measured on Gaurav's clips: 98%
whole-clip accuracy became 69% in live replay before training on live-length crops.

replay(): feeds one recording frame by frame through the REAL GestureRecognizer logic, with
0.6 s of the hand resting before and after (the camera keeps running around a gesture), and
returns the first gesture that fired.

live_metrics(): per test person
  live_recall      gesture takes where the right gesture fired
  live_wrong       gesture takes where a DIFFERENT gesture fired (the dangerous error)
  live_miss        gesture takes where nothing fired (user has to repeat it)
  live_false_fire  'none' takes (natural movement) where any gesture fired
  live_score       live_recall - 2 * live_wrong - 2 * live_false_fire  (used to pick the recipe)

personal_split(): the "quick setup" a new user does in the app: the first k takes of each
gesture build their prototypes (learning/enrollment.py), the remaining takes are scored.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from canvas_app.common.vocabulary import ALL_CLASSES, NON_COMMAND
from canvas_app.learning.dataset import Clip, RawClip, window_crops
from canvas_app.learning.enrollment import Prototypes, build_prototypes
from canvas_app.learning.recognizer import GestureRecognizer

PAD_S = 0.6                  # hand at rest before and after each take
PERSONAL_TAKES = 2           # takes per gesture in the in-app quick setup
SCORE_PENALTY = 2.0          # a wrong command or a false fire costs twice a missed gesture


@dataclass
class _Hand:
    """The two fields GestureRecognizer.update reads from a HandState."""
    handedness: str
    landmarks: np.ndarray


BatchRunner = Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]


def torch_batch_runner(model, chunk: int = 2048) -> BatchRunner:
    """Wrap a trained torch GestureModel: features (B, T, V, C) -> (logits (B, K), unit embeddings (B, D))."""
    import torch
    model.eval()
    dev = next(model.parameters()).device

    def run(feats: np.ndarray):
        logits, embs = [], []
        with torch.no_grad():
            for i in range(0, len(feats), chunk):
                x = torch.from_numpy(np.ascontiguousarray(feats[i:i + chunk], dtype=np.float32)).to(dev)
                e = model.backbone(x)
                logits.append(model.head(e).float().cpu().numpy())
                embs.append(torch.nn.functional.normalize(e, dim=1).float().cpu().numpy())
        return np.concatenate(logits), np.concatenate(embs)
    return run


def single_runner(batch: BatchRunner) -> Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """Per-window runner for GestureRecognizer.from_runner."""
    def run(feats: np.ndarray):
        lg, em = batch(feats[None])
        return lg[0], em[0]
    return run


class _Recorder:
    """Pass 1: note every window the recogniser asks about; answer 'none' so nothing fires."""

    def __init__(self, n_classes: int, none_idx: int) -> None:
        self.feats: List[np.ndarray] = []
        self.answer = np.zeros(n_classes)
        self.answer[none_idx] = 50.0

    def __call__(self, feats: np.ndarray):
        self.feats.append(feats)
        return self.answer, None


class _Player:
    """Pass 2: give back the batched model outputs in the same order."""

    def __init__(self, logits: np.ndarray, embs: np.ndarray) -> None:
        self.logits, self.embs, self.i = logits, embs, 0

    def __call__(self, feats: np.ndarray):
        out = self.logits[self.i], self.embs[self.i]
        self.i += 1
        return out


def padded(raw: RawClip, pad_s: float = PAD_S) -> Tuple[np.ndarray, np.ndarray]:
    """The take with the first/last visible pose held for pad_s on both sides."""
    lm, ts = raw.landmarks, raw.timestamps
    ok = ~np.isnan(lm).any(axis=(1, 2))
    if not ok.any() or len(ts) < 2:
        return lm, ts
    dt = float(ts[-1] - ts[0]) / (len(ts) - 1)
    n = int(round(pad_s / max(dt, 1e-3)))
    first, last = lm[ok][0], lm[ok][-1]
    lm = np.concatenate([np.repeat(first[None], n, 0), lm, np.repeat(last[None], n, 0)])
    ts = np.concatenate([ts[0] - dt * np.arange(n, 0, -1), ts, ts[-1] + dt * np.arange(1, n + 1)])
    return lm, ts


def replay(rec: GestureRecognizer, raw: RawClip, pad_s: float = PAD_S) -> Optional[str]:
    """First gesture the live recogniser fires on this take (None if nothing fires)."""
    rec.reset()
    rec.aspect = raw.aspect
    side = "right" if raw.handedness.lower().startswith("r") else "left"
    lm, ts = padded(raw, pad_s)
    first: Optional[str] = None
    for t, pts in zip(ts, lm):          # always to the end: replay_all relies on the same call count
        hands = [] if np.isnan(pts).any() else [_Hand(side, pts)]
        for ev in rec.update(hands, float(t)):        # type: ignore[arg-type] - duck-typed HandState
            first = first or ev.label
    return first


def record_outputs(rec: GestureRecognizer, raws: Sequence[RawClip],
                   batch: BatchRunner) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Pass 1 of replay_all: (logits, embeddings) for every window the recogniser will ask about.
    Depends only on the hand input, so it can be reused for any tau or prototypes."""
    keep = rec.runner
    try:
        recorder = _Recorder(len(rec.classes), rec.none_idx)
        rec.runner = recorder
        protos, rec.prototypes = rec.prototypes, None
        try:
            for r in raws:
                replay(rec, r)
        finally:
            rec.prototypes = protos
        return batch(np.stack(recorder.feats)) if recorder.feats else None
    finally:
        rec.runner = keep


def replay_all(rec: GestureRecognizer, raws: Sequence[RawClip],
               batch: Optional[BatchRunner] = None,
               outputs: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> List[Optional[str]]:
    """replay() over many takes. With `batch`, the model runs once over all windows (fast on a GPU);
    `outputs` (from record_outputs on the same takes) skips even that.

    Exact, not an approximation: which windows the recogniser evaluates depends only on the hand
    input (buffer length, lost frames), never on the model's answers, so pass 1 can collect them
    with a dummy model and pass 2 replays the real answers in the same order.
    """
    if batch is None and outputs is None:
        return [replay(rec, r) for r in raws]
    if outputs is None:
        outputs = record_outputs(rec, raws, batch)
        if outputs is None:
            return [None] * len(raws)
    keep = rec.runner
    try:
        rec.runner = _Player(*outputs)
        return [replay(rec, r) for r in raws]
    finally:
        rec.runner = keep


def live_metrics(rec: GestureRecognizer, raws: Sequence[RawClip], batch: Optional[BatchRunner] = None,
                 outputs: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> Dict:
    hit = wrong = miss = n_g = fired_none = n_none = 0
    per: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    for raw, got in zip(raws, replay_all(rec, raws, batch, outputs)):
        if raw.label == NON_COMMAND:
            n_none += 1
            fired_none += got is not None
            continue
        n_g += 1
        per[raw.label][1] += 1
        if got == raw.label:
            hit += 1
            per[raw.label][0] += 1
        elif got is None:
            miss += 1
        else:
            wrong += 1
    nan = float("nan")
    out = {"live_recall": hit / n_g if n_g else nan, "live_wrong": wrong / n_g if n_g else nan,
           "live_miss": miss / n_g if n_g else nan,
           "live_false_fire": fired_none / n_none if n_none else nan,
           "live_per_class": {k: v[0] / v[1] for k, v in sorted(per.items())},
           "live_n": {"gestures": n_g, "none": n_none}}
    out["live_score"] = live_score(out)
    return out


def live_score(m: Dict) -> float:
    vals = [m.get(k, float("nan")) for k in ("live_recall", "live_wrong", "live_false_fire")]
    r, w, f = (0.0 if v != v else v for v in vals)      # NaN (no such takes) counts as 0
    return float(r - SCORE_PENALTY * w - SCORE_PENALTY * f)


def personal_split(clips: Sequence[Clip], k: int = PERSONAL_TAKES) -> Tuple[List[Clip], List[Clip]]:
    """(setup, rest): the first k takes of every gesture and hand form the quick setup.
    'none' takes are never used for setup (the app doesn't ask people to record 'nothing')."""
    seen: Dict[Tuple[int, str], int] = defaultdict(int)
    setup, rest = [], []
    for c in sorted((c for c in clips if c.raw is not None), key=lambda c: c.path):
        key = (c.label, c.handedness.lower())
        if ALL_CLASSES[c.label] != NON_COMMAND and seen[key] < k:
            seen[key] += 1
            setup.append(c)
        else:
            rest.append(c)
    return setup, rest


def prototypes_from(rec: GestureRecognizer, setup: Sequence[Clip]) -> Optional[Prototypes]:
    """Prototypes from setup takes: the whole take plus its live-length windows
    (the same recipe as learning/enrollment.py uses in the app)."""
    embs: Dict[str, List[np.ndarray]] = defaultdict(list)
    for c in setup:
        crops = window_crops(c.raw, c.user, c.path) if c.raw is not None else []
        for f in [c.features] + [w.features for w in crops]:
            _, emb = rec._run(f)                    # noqa: SLF001 - same model as live
            if emb is not None:
                embs[ALL_CLASSES[c.label]].append(np.asarray(emb, np.float32))
    if not any(k != NON_COMMAND for k in embs):
        return None
    return build_prototypes(dict(embs))
