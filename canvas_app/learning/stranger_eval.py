"""Stranger test: replay held-out people's clips (IPN Hand people at their own webcams, Jester
validation people) through the live recogniser, frame by frame as the live system runs.

Our leave-one-person-out test has only 3 people: one model re-trained with another random seed moved
its live score from 0.266 to 0.154 (16 Dec), as much as any difference between training recipes.
Many people the models never saw separate recipes far better.

Honest protocol (`--pick-tau`): the people are split in two halves by person (`person_of`): the
confidence threshold tau, then a stricter threshold per gesture where the cal half has enough examples
of it (`fit_class_taus`), are chosen on the "cal" half and the result is reported on the "report" half,
so the number is not tuned on the people it is measured on. `--apply` writes the chosen thresholds
into the model's json (what the live recogniser loads).

A clips folder may carry a cap per gesture, `data/clips_hagrid/fist:600` (random, fixed seed).

    python -m canvas_app.learning.stranger_eval models/gesture models/candidates/x \
        --clips data/clips_ipn/test data/clips_jester/val --pick-tau
    -> results/stranger/<name>.json
Never train on the clips you test with.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from canvas_app.learning.dataset import RawClip
from canvas_app.learning.live_eval import live_metrics, record_outputs, replay_all
from canvas_app.learning.recognizer import GestureRecognizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TAU_GRID = (0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995)
CLASS_TAU_MIN_POSITIVES = 20     # fit a gesture's own threshold only with this many cal examples of it
IPN_PERSON = re.compile(r"^(\w+?_\d+_[RL])_\d+_")


def person_of(path: Path) -> str:
    """Who performed a clip. IPN file names start with the person (e.g. 1CM42_7_L_201_003_0 ->
    1CM42_7_L: the 4 videos of one person share it). Other sources: one person per source video."""
    m = IPN_PERSON.match(path.stem)
    if m:
        return "ipn:" + m.group(1)
    return f"{path.parent.parent.name}:{path.stem}"      # Jester video id / HaGRID photo: one person each


def half_of(person: str) -> str:
    """Stable split of people into 'cal' and 'report' halves."""
    return "cal" if int(hashlib.md5(person.encode()).hexdigest(), 16) % 2 == 0 else "report"


def clip_spec(spec) -> Tuple[Path, Optional[int]]:
    """'folder' or 'folder:N' (at most N clips per gesture)."""
    s = str(spec)
    head, _, tail = s.rpartition(":")
    if head and tail.isdigit():
        return Path(head), int(tail)
    return Path(s), None


def load_raws(root, half: str = "all") -> List[RawClip]:
    root, cap = clip_spec(root)
    files = sorted(Path(root).rglob("*.npz"))
    if cap is not None:
        by_label: Dict[str, List[Path]] = defaultdict(list)
        for f in files:
            by_label[f.parent.name].append(f)
        rng = np.random.default_rng(0)
        files = sorted(f for fs in by_label.values()
                       for f in (fs if len(fs) <= cap else [fs[i] for i in rng.choice(len(fs), cap, replace=False)]))
    raws = []
    for f in files:
        if half != "all" and half_of(person_of(f)) != half:
            continue
        z = np.load(f, allow_pickle=False)
        raws.append(RawClip(np.asarray(z["landmarks"], np.float64)[..., :2], np.asarray(z["timestamps"], np.float64),
                            str(z["handedness"]), str(z["label"]), float(z["aspect"])))
    return raws


def model_name(model_dir: Path) -> str:
    active = model_dir / "active.json"
    if active.is_file():
        return json.loads(active.read_text(encoding="utf-8"))["name"]
    return sorted(model_dir.glob("*.onnx"))[0].stem


def onnx_batch(rec: GestureRecognizer, chunk: int = 4096):
    """Run the recogniser's ONNX model over many windows at once (raw logits, embeddings)."""
    def run(feats: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        logits, embs = [], []
        for i in range(0, len(feats), chunk):
            outs = rec.session.run(None, {"x": feats[i:i + chunk].astype(np.float32)})
            lg = np.asarray(outs[0])
            logits.append(lg)
            embs.append(np.asarray(outs[1]) if len(outs) > 1 else np.zeros((len(lg), 1), np.float32))
        return np.concatenate(logits), np.concatenate(embs)
    return run


def mistakes(rec: GestureRecognizer, raws: Sequence[RawClip], outputs) -> Dict[str, Dict[str, int]]:
    """true label -> {fired label: count} for every wrong fire (incl. fires on 'none')."""
    out: Dict[str, Counter] = defaultdict(Counter)
    for raw, got in zip(raws, replay_all(rec, raws, outputs=outputs)):
        if got is not None and got != raw.label:
            out[raw.label][got] += 1
    return {k: dict(v.most_common()) for k, v in sorted(out.items())}


def fit_class_taus(rec: GestureRecognizer, cal: Sequence[RawClip], outputs) -> Dict[str, float]:
    """Coordinate search: a stricter threshold per gesture where it raises the cal score. Only gestures
    with enough cal examples (otherwise a stricter threshold always 'wins' by never firing)."""
    counts = Counter(r.label for r in cal)
    rec.tau_class = {}
    best = live_metrics(rec, cal, outputs=outputs)["live_score"]
    for label in rec.classes:
        if label == rec.classes[rec.none_idx] or counts[label] < CLASS_TAU_MIN_POSITIVES:
            continue
        keep = None
        for t in TAU_GRID:
            if t <= rec.tau:
                continue
            rec.tau_class[label] = t
            sc = live_metrics(rec, cal, outputs=outputs)["live_score"]
            if sc > best + 1e-9:
                best, keep = sc, t
        if keep is None:
            rec.tau_class.pop(label, None)
        else:
            rec.tau_class[label] = keep
    return dict(rec.tau_class)


def _round(m: Dict) -> Dict:
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}


def evaluate(model_dir: Path, raws: Sequence[RawClip], taus: Sequence[Optional[float]] = (None,),
             cal: Optional[Sequence[RawClip]] = None) -> Dict[str, Dict]:
    """Metrics per tau. With `cal` clips, also 'picked': tau chosen on cal, measured on raws."""
    name = model_name(model_dir)
    rec = GestureRecognizer(name, model_dir=model_dir)
    default_tau = rec.tau
    outputs = record_outputs(rec, raws, onnx_batch(rec))
    out: Dict[str, Dict] = {}
    for tau in taus:
        rec.tau = default_tau if tau is None else tau
        out[f"tau={rec.tau:.3f}"] = _round(live_metrics(rec, raws, outputs=outputs))
    if cal:
        cal_out = record_outputs(rec, cal, onnx_batch(rec))
        best, best_score = default_tau, -np.inf
        for tau in TAU_GRID:
            rec.tau = tau
            s = live_metrics(rec, cal, outputs=cal_out)["live_score"]
            if s > best_score:
                best, best_score = tau, s
        rec.tau = best
        m = _round(live_metrics(rec, raws, outputs=outputs))
        m["cal_score"] = round(float(best_score), 3)
        out[f"picked tau={best:.3f}"] = m
        class_taus = fit_class_taus(rec, cal, cal_out)
        m = _round(live_metrics(rec, raws, outputs=outputs))
        m["tau"], m["tau_class"] = best, class_taus
        m["mistakes"] = mistakes(rec, raws, outputs)
        out["picked per gesture"] = m
    return out


# the stranger test the live model was chosen with (17 Dec): people of these sets, cal / report halves
STRANGER_CLIPS = ("data/clips_ipn/test", "data/clips_jester/val", "data/clips_jester_more/val/wave",
                  "data/clips_hagrid/fist:400")
FIT_GRID = {"tau": (0.65, 0.70, 0.75, 0.80, 0.85, 0.90), "fist": (0.0, 0.99), "confirm": (2, 3, 4)}


def three_numbers(rec: GestureRecognizer, raws: Sequence[RawClip], outputs) -> Tuple[float, float, float, Dict]:
    """recall (gestures caught), precision (right gesture when one fires), ignored (non-gestures quiet)."""
    m = live_metrics(rec, raws, outputs=outputs)
    prec = m["live_recall"] / max(m["live_recall"] + m["live_wrong"], 1e-9)
    return m["live_recall"], prec, 1.0 - m["live_false_fire"], m


def fit_strangers(model_dir: Path, clips: Sequence[str] = STRANGER_CLIPS) -> Dict:
    """Choose tau, the fist tau and frames-in-a-row on the cal half (best worst-of-three), report once on
    the report half. Returns {"recall", "precision", "ignored", "per_class", "tau", "tau_class", "confirm"}."""
    import itertools
    rec = GestureRecognizer(model_name(model_dir), model_dir=model_dir)
    sets = {h: [r for c in clips for r in load_raws(c, h)] for h in ("cal", "report")}   # paths from the repo root
    outs = {h: record_outputs(rec, sets[h], onnx_batch(rec)) for h in sets}
    best = None
    for tau, ftau, conf in itertools.product(FIT_GRID["tau"], FIT_GRID["fist"], FIT_GRID["confirm"]):
        rec.tau, rec.tau_class, rec.confirm = tau, ({"fist": ftau} if ftau else {}), conf
        r, pr, ig, _ = three_numbers(rec, sets["cal"], outs["cal"])
        row = (min(r, pr, ig), tau, ftau, conf)
        if best is None or row > best:
            best = row
    _, tau, ftau, conf = best
    rec.tau, rec.tau_class, rec.confirm = tau, ({"fist": ftau} if ftau else {}), conf
    r, pr, ig, m = three_numbers(rec, sets["report"], outs["report"])
    return {"recall": round(r, 3), "precision": round(pr, 3), "ignored": round(ig, 3),
            "per_class": {k: round(v, 3) for k, v in m["live_per_class"].items()},
            "tau": tau, "tau_class": dict(rec.tau_class), "confirm": conf}


def apply_thresholds(model_dir: Path, tau: float, tau_class: Dict[str, float],
                     confirm_frames: Optional[int] = None) -> None:
    """Write the chosen thresholds into the model's json (the live recogniser reads tau + tau_class
    + confirm_frames)."""
    path = model_dir / f"{model_name(model_dir)}.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["tau_before_stranger_fit"] = meta.get("tau_before_stranger_fit", meta["tau"])
    meta["tau"], meta["tau_class"] = float(tau), {k: float(v) for k, v in tau_class.items()}
    if confirm_frames is not None:
        meta["confirm_frames"] = int(confirm_frames)
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  wrote tau {tau:.3f} + {tau_class} into {path}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Replay held-out people's clips through trained models")
    p.add_argument("models", nargs="+", type=Path, help="model folders (with <name>.onnx/.json)")
    p.add_argument("--clips", nargs="+", default=[PROJECT_ROOT / "data" / "clips_ipn" / "test"])
    p.add_argument("--tau", type=float, nargs="*", default=None, help="also test these confidence thresholds")
    p.add_argument("--pick-tau", action="store_true",
                   help="choose tau on half of the people, report on the other half")
    p.add_argument("--apply", action="store_true",
                   help="with --pick-tau: write the chosen thresholds into each model's json")
    p.add_argument("--name", default=None, help="result file name (default: first clips folder)")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "stranger")
    a = p.parse_args(argv)
    if a.apply and not a.pick_tau:
        p.error("--apply needs --pick-tau")
    half = "report" if a.pick_tau else "all"
    raws = [r for c in a.clips for r in load_raws(c, half)]
    cal = [r for c in a.clips for r in load_raws(c, "cal")] if a.pick_tau else None
    counts = dict(Counter(r.label for r in raws))
    print(f"{len(raws)} clips ({half} people) from {[str(c) for c in a.clips]}: {counts}"
          + (f"; {len(cal)} for choosing tau" if cal else ""))
    taus: List[Optional[float]] = [None, *(a.tau or [])]
    report = {"clips": [str(c) for c in a.clips], "people": half, "counts": counts, "models": {}}
    for md in a.models:
        res = evaluate(md, raws, taus, cal)
        report["models"][str(md)] = res
        for key, m in res.items():
            print(f"{str(md):42s} {key:18s} score {m['live_score']:+.3f}  recall {m['live_recall']:.3f}  "
                  f"wrong {m['live_wrong']:.3f}  false fire {m['live_false_fire']:.3f}  "
                  f"per class { {k: round(v, 2) for k, v in m['live_per_class'].items()} }"
                  + (f"  taus {m['tau_class']}" if "tau_class" in m else "")
                  + (f"  mistakes {m['mistakes']}" if "mistakes" in m else ""), flush=True)
        if a.apply:
            m = res["picked per gesture"]
            apply_thresholds(md, m["tau"], m["tau_class"])
    a.out.mkdir(parents=True, exist_ok=True)
    name = a.name or clip_spec(a.clips[0])[0].name
    (a.out / f"{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
