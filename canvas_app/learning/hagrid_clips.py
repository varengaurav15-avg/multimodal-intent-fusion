"""Held-pose gesture clips for training, built from HaGRIDv2 still hands (tens of thousands of people).

Why (16 Dec): with 3 recorded people, point / peace / fist and "nothing" are learned from very few
hands. HaGRIDv2 has these shapes from ~65,000 different people, but only as still photos (21 2-D
landmarks per hand, no image size, no left/right). This turns each still hand into a short clip that
looks like one of our own recordings:

  1. Image shape. HaGRID landmarks are fractions of a Full-HD photo, portrait or landscape, which is
     not recorded. For each hand the orientation is picked whose palm (wrist + 4 knuckles) matches
     the palm of our own recordings better (Procrustes residual, either chirality); a hand is used
     only when one orientation fits at least 3x better (CLEAR). Checked on our own recordings
     re-cast as portrait / landscape photos (`check_aspect`): 93-100% right on the hands kept
     for point / peace / fist, ~87% for "nothing" shapes; about half the hands are kept.
  2. Hand side. A 2-D hand only shows its chirality (thumb side of the palm). Which chirality goes
     with which hand for each gesture is read from our own recordings (`chirality_rule`), so the
     (shape, handedness) pairs look like ours whatever HaGRID's camera convention is. No mirroring.
  3. Motion. A held pose in our recordings still moves: the arm drifts, the hand turns a little.
     Each synthetic clip copies the frame-by-frame palm motion (translation, rotation, scale) of a
     random real recording of the same gesture by the same hand, starting where that recording
     started, plus small smoothed landmark jitter like the hand tracker's.

Class mapping (HaGRID -> ours): one, point -> point; peace -> peace; fist -> fist; none: palm, stop,
stop_inverted, like, dislike, call, rock, three, three2, three3, four, no_gesture, little_finger,
middle_finger. Not used (too close to one of ours to be a safe "nothing", or two hands): ok, grip,
grabbing, mute, three_gun, thumb_index(2), two_up(_inverted), peace_inverted, hand_heart(2), holy,
take_picture, timeout, xsign.

    python -m canvas_app.learning.hagrid_clips --ann data/hagrid/annotations [--per-class 6000]
    -> data/clips_hagrid/<label>/<id>.npz   (same format as data/clips; user "hagrid")

Training uses them like Jester: `train --extra data/clips_jester/train:400 data/clips_hagrid:1500`.
Licence: HaGRID uses a variant of CC BY-SA 4.0; cite it in the report. Only landmarks, no images.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from canvas_app.learning.dataset import save_clip

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "data" / "clips_hagrid"
OWN_DIR = PROJECT_ROOT / "data" / "clips"

TO_OURS = {"one": "point", "point": "point", "peace": "peace", "fist": "fist"}
NONE_SOURCES = ("palm", "stop", "stop_inverted", "like", "dislike", "call", "rock", "three", "three2", "three3",
                "four", "no_gesture", "little_finger", "middle_finger")
LABELS = ("point", "peace", "fist", "none")
ASPECTS = (9 / 16, 16 / 9)                # Full-HD photo, portrait or landscape
CLEAR = 0.33                             # the other orientation must fit 3x worse
PALM = (0, 5, 9, 13, 17)                 # wrist + index / middle / ring / pinky knuckles
MAX_RESIDUAL = 0.25                      # palm too unlike a palm at every aspect: bad landmarks
JITTER = 0.012                           # landmark jitter, fraction of the hand length
MAX_PER_PERSON = 3                       # spread each class over as many people as possible


# ------------------------------------------------------------------ geometry
def _norm(p: np.ndarray) -> Optional[np.ndarray]:
    q = p - p.mean(axis=0)
    s = float(np.linalg.norm(q))
    return q / s if s > 1e-9 else None


def procrustes_residual(p: np.ndarray, template: np.ndarray) -> float:
    """Distance between two (n, 2) point sets after the best translation, scale and rotation."""
    a, b = _norm(p), _norm(template)
    if a is None or b is None:
        return float("inf")
    u, s, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt)) or 1.0
    s = s.copy()
    s[-1] *= d                            # rotation only, no reflection
    return float(max(0.0, 2.0 - 2.0 * s.sum()))


def chirality(true_xy: np.ndarray) -> int:
    """+1 / -1: on which side of the wrist->knuckles line the pinky lies (image units, y down)."""
    v1, v2 = true_xy[5] - true_xy[0], true_xy[17] - true_xy[0]
    return 1 if float(v1[0] * v2[1] - v1[1] * v2[0]) > 0 else -1


def estimate_aspect(lm: np.ndarray, template: np.ndarray) -> Tuple[float, float, float]:
    """(aspect, residual, ratio): the photo shape that makes this hand's palm most palm-like, its
    residual, and best / second-best residual (small = clear)."""
    mirrored = template * np.array([-1.0, 1.0])
    scored = []
    for a in ASPECTS:
        p = lm[list(PALM), :2] * np.array([a, 1.0])
        scored.append((min(procrustes_residual(p, template), procrustes_residual(p, mirrored)), a))
    scored.sort()
    best, second = scored[0], scored[1] if len(scored) > 1 else (float("inf"), 0.0)
    return best[1], best[0], best[0] / max(second[0], 1e-12)


def similarity(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """(scale, 2x2 rotation, translation) with dst ~ scale * R @ (src - mean_src) + mean_dst."""
    a, b = src - src.mean(axis=0), dst - dst.mean(axis=0)
    u, s, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt)) or 1.0
    dm = np.diag([1.0, d])
    rot = (u @ dm @ vt).T
    scale = float((s * np.array([1.0, d])).sum() / max((a ** 2).sum(), 1e-12))
    return scale, rot, dst.mean(axis=0) - src.mean(axis=0)


# ------------------------------------------------------------------ our recordings (reference)
@dataclass
class Motion:
    """The palm motion of one of our recordings, in true image units (x * aspect)."""
    times: np.ndarray                     # (N,) s from the start
    center0: np.ndarray                   # palm centre at the first frame
    scale0: float                         # palm size at the first frame
    steps: List[Optional[Tuple[float, np.ndarray, np.ndarray]]]   # per frame vs frame 0, None = hand lost
    aspect: float
    handedness: str


def _true(lm: np.ndarray, aspect: float) -> np.ndarray:
    return lm[..., :2] * np.array([aspect, 1.0])


def load_own(root: Path = OWN_DIR) -> Dict[str, List[Tuple[np.ndarray, float, str]]]:
    """label -> [(landmarks (N,21,3), aspect, handedness)] of our recordings of the held poses."""
    out: Dict[str, List[Tuple[np.ndarray, float, str]]] = defaultdict(list)
    for f in sorted(Path(root).rglob("*.npz")):
        try:
            z = np.load(f, allow_pickle=False)
            label = str(z["label"])
            if label in LABELS:
                out[label].append((np.asarray(z["landmarks"], np.float64), float(z["aspect"]), str(z["handedness"])))
        except Exception:  # noqa: BLE001 - a damaged file is skipped
            continue
    return out


def palm_template(own: Dict[str, List[Tuple[np.ndarray, float, str]]]) -> np.ndarray:
    """Mean palm shape of our recordings (right-hand chirality, wrist->middle knuckle pointing up)."""
    shapes = []
    for label in ("point", "peace", "fist"):
        for lm, aspect, _ in own.get(label, []):
            for fr in lm[:: max(1, len(lm) // 4)]:
                if np.isnan(fr[0, 0]):
                    continue
                p = _true(fr, aspect)[list(PALM)]
                if chirality(_true(fr, aspect)) < 0:
                    p = p * np.array([-1.0, 1.0])
                v = p[2] - p[0]                               # wrist -> middle knuckle
                ang = np.arctan2(v[0], -v[1])                 # rotate so it points up (-y)
                c, s = np.cos(ang), np.sin(ang)
                q = _norm(p @ np.array([[c, -s], [s, c]]).T)
                if q is not None:
                    shapes.append(q)
    mean = _norm(np.mean(shapes, axis=0)) if shapes else None
    if mean is None:
        raise SystemExit("No recordings of point / peace / fist under data/clips: the palm template needs them")
    return mean


def chirality_rule(own: Dict[str, List[Tuple[np.ndarray, float, str]]]) -> Dict[str, Dict[int, str]]:
    """label -> {chirality: the hand our people use with that chirality} ('_all' = pooled)."""
    counts: Dict[str, Counter] = defaultdict(Counter)
    for label, takes in own.items():
        for lm, aspect, hand in takes:
            ok = ~np.isnan(lm[:, 0, 0])
            if not ok.any():
                continue
            fr = lm[np.flatnonzero(ok)[len(np.flatnonzero(ok)) // 2]]
            key = (chirality(_true(fr, aspect)), hand.capitalize())
            counts[label][key] += 1
            if label != "none":
                counts["_all"][key] += 1
    rule: Dict[str, Dict[int, str]] = {}
    for label, c in counts.items():
        rule[label] = {ch: ("Right" if c[(ch, "Right")] >= c[(ch, "Left")] else "Left") for ch in (1, -1)}
    return rule


def motions(own: Dict[str, List[Tuple[np.ndarray, float, str]]]) -> Dict[Tuple[str, str], List[Motion]]:
    """(label, hand) -> palm motions of our recordings."""
    out: Dict[Tuple[str, str], List[Motion]] = defaultdict(list)
    for label, takes in own.items():
        for lm, aspect, hand in takes:
            ok = np.flatnonzero(~np.isnan(lm[:, 0, 0]))
            if len(ok) < 8:
                continue
            lm = lm[ok[0]:]
            p0 = _true(lm[0], aspect)[list(PALM)]
            steps: List[Optional[Tuple[float, np.ndarray, np.ndarray]]] = []
            for fr in lm:
                steps.append(None if np.isnan(fr[0, 0]) else similarity(p0, _true(fr, aspect)[list(PALM)]))
            n = len(lm)
            times = np.arange(n) / 30.0
            out[(label, hand.capitalize())].append(Motion(times, p0.mean(axis=0), float(np.linalg.norm(p0 - p0.mean(axis=0))),
                                                          steps, aspect, hand.capitalize()))
    return out


# ------------------------------------------------------------------ synthesis
def synthesize(hand_xy: np.ndarray, motion: Motion, rng: np.random.Generator) -> np.ndarray:
    """(N, 21, 3) landmarks in our image convention: a HaGRID hand moving like one of our recordings."""
    palm = hand_xy[list(PALM)]
    c, size = palm.mean(axis=0), float(np.linalg.norm(palm - palm.mean(axis=0)))
    ang = np.radians(rng.uniform(-12, 12))
    r0 = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    shape = ((hand_xy - c) @ r0.T) * (motion.scale0 / max(size, 1e-9))
    hand_len = float(np.linalg.norm(shape[9] - shape[0])) or 0.05
    n = len(motion.steps)
    noise = rng.normal(0.0, 1.0, (n, 21, 2))
    for t in range(1, n):                                    # smoothed, like tracker wobble
        noise[t] = 0.6 * noise[t - 1] + 0.8 * noise[t]
    noise *= JITTER * hand_len / 1.25
    out = np.full((n, 21, 3), np.nan, np.float64)
    for t, step in enumerate(motion.steps):
        if step is None:
            continue
        s, rot, d = step
        xy = (s * shape) @ rot.T + motion.center0 + d + noise[t]
        out[t, :, 0] = xy[:, 0] / motion.aspect
        out[t, :, 1] = xy[:, 1]
        out[t, :, 2] = 0.0
    return out


def read_hands(ann_dir: Path, source: str) -> List[Tuple[str, np.ndarray]]:
    """[(person id, (21, 2) landmarks)] of every hand of one HaGRID class, all splits."""
    hands = []
    for split in ("train", "val", "test"):
        f = ann_dir / split / f"{source}.json"
        if not f.is_file():
            continue
        data = json.loads(f.read_text(encoding="utf-8"))
        for entry in data.values():
            labels = entry.get("labels") or []
            marks = entry.get("hand_landmarks") or []
            for lab, pts in zip(labels, marks):
                if lab != source or not pts or len(pts) != 21:
                    continue
                arr = np.asarray(pts, np.float64)
                if arr.ndim == 2 and arr.shape[1] >= 2 and not np.isnan(arr).any():
                    hands.append((str(entry.get("user_id", "")), arr[:, :2]))
    return hands


def pick_people(hands: List[Tuple[str, np.ndarray]], n: int, rng: random.Random) -> List[Tuple[str, np.ndarray]]:
    """Up to n hands, at most MAX_PER_PERSON per person, as many different people as possible."""
    by_user: Dict[str, List[np.ndarray]] = defaultdict(list)
    for u, h in hands:
        by_user[u].append(h)
    users = sorted(by_user)
    rng.shuffle(users)
    chosen: List[Tuple[str, np.ndarray]] = []
    for round_ in range(MAX_PER_PERSON):
        for u in users:
            if len(chosen) >= n:
                return chosen
            if round_ < len(by_user[u]):
                chosen.append((u, by_user[u][round_]))
    return chosen


def check_aspect(own, template) -> Dict[str, Dict[str, float]]:
    """Our own recordings re-cast as portrait / landscape photos: how many hands the estimator
    keeps (CLEAR) and how often it then picks the right orientation, per gesture."""
    out = {}
    for label, takes in own.items():
        hit = kept = tot = 0
        for lm, aspect, _ in takes:
            fr = lm[len(lm) // 2]
            if np.isnan(fr[0, 0]):
                continue
            for a_true in ASPECTS:
                fake = _true(fr, aspect)
                fake[:, 0] /= a_true
                a, _, ratio = estimate_aspect(fake, template)
                tot += 1
                if ratio <= CLEAR:
                    kept += 1
                    hit += abs(a - a_true) < 0.01
        out[label] = {"kept": round(kept / max(tot, 1), 3), "right_when_kept": round(hit / max(kept, 1), 3)}
    return out


def build(ann_dir: Path, out: Path, per_class: int, seed: int = 0) -> Dict[str, object]:
    t0 = time.time()
    rng_py, rng = random.Random(seed), np.random.default_rng(seed)
    own = load_own()
    template = palm_template(own)
    rule = chirality_rule(own)
    moves = motions(own)
    report: Dict[str, object] = {"check": check_aspect(own, template), "chirality_rule": {k: {str(c): h for c, h in v.items()}
                                                                                          for k, v in rule.items()}}
    print("Aspect check on our own clips:", report["check"], flush=True)
    sources: Dict[str, List[str]] = defaultdict(list)
    for src, ours in TO_OURS.items():
        sources[ours].append(src)
    sources["none"] = list(NONE_SOURCES)
    counts: Counter = Counter()
    aspects: Counter = Counter()
    rejected: Counter = Counter()
    people: Dict[str, int] = {}
    for label in LABELS:
        srcs = sources[label]
        quota = [per_class // len(srcs) + (1 if i < per_class % len(srcs) else 0) for i in range(len(srcs))]
        users_here = set()
        for src, q in zip(srcs, quota):
            hands = read_hands(ann_dir, src)
            picked = pick_people(hands, int(q * 3) + 20, rng_py)         # spare: ~half are unclear
            print(f"  {src:<14} -> {label:<6} {len(hands):6d} hands, {len({u for u, _ in hands}):6d} people", flush=True)
            n = 0
            for i, (user, h) in enumerate(picked):
                if n >= q:
                    break
                a, res, ratio = estimate_aspect(h, template)
                if res > MAX_RESIDUAL:
                    rejected["palm"] += 1
                    continue
                if ratio > CLEAR:
                    rejected["orientation_unclear"] += 1
                    continue
                xy = h * np.array([a, 1.0])
                hand = rule.get(label, rule["_all"])[chirality(xy)]
                pool = moves.get((label, hand)) or moves.get((label, "Right" if hand == "Left" else "Left"))
                if not pool:
                    rejected["no_motion"] += 1
                    continue
                m = pool[rng_py.randrange(len(pool))]
                lm = synthesize(xy, m, rng)
                save_clip(out / label / f"{src}_{i:05d}.npz", lm, m.times, hand, label, "hagrid", m.aspect)
                aspects[f"{a:.2f}"] += 1
                users_here.add(user)
                counts[label] += 1
                n += 1
        people[label] = len(users_here)
    report.update({"counts": dict(counts), "people": people, "aspect_picked": dict(aspects), "rejected": dict(rejected),
                   "per_class": per_class, "minutes": round((time.time() - t0) / 60, 1)})
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved:", dict(counts), "from people:", people, "aspects:", dict(aspects), "rejected:", dict(rejected))
    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Held-pose clips from HaGRIDv2 still hands")
    p.add_argument("--ann", type=Path, default=PROJECT_ROOT / "data" / "hagrid" / "annotations")
    p.add_argument("--out", type=Path, default=OUT_DIR)
    p.add_argument("--per-class", type=int, default=6000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    build(a.ann, a.out, a.per_class, a.seed)


if __name__ == "__main__":
    main()
