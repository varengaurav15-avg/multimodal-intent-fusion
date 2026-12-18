"""IPN Hand (50 people filmed by their own PC webcams, touchless-screen gestures) -> training clips.

IPN Hand (Benitez-Garcia et al., ICPR 2020, CC BY 4.0) is the public dataset closest to our setting:
a person in front of a computer webcam, 640x480 at 30 fps, long recordings with every gesture and
the natural movement between gestures annotated (start / end frame). Only landmarks are kept.

Class mapping (IPN id -> ours):
  B0A pointing with one finger -> point        G05 throw left -> swipe_left    G04 throw down -> swipe_down
  none: D0X non-gesture (natural hand movement between gestures), G03 throw up, G06 throw right
  not used (too close to one of ours to be a safe "nothing"): B0B pointing with two fingers (~peace),
  G01/G02/G08/G09 clicks (~point / pinch), G07 open twice, G10/G11 zoom (~pinch)

Mirroring: decided from the data like Jester: "throw left" is to the person's left, which moves
image-LEFT in our selfie view. If it moves image-right the videos are un-mirrored and are flipped.
The hand used comes from the dataset's metadata (Right / Left per video), not from MediaPipe.

    python -m canvas_app.learning.ipn_import [--src data/ipn] [--workers 24]
    -> data/clips_ipn/<train|test>/<label>/<video>_<n>.npz (+ meta.json); tracking cached in data/ipn/_tracks
The split is IPN's own (each person only on one side): train on data/clips_ipn/train, test strangers
on data/clips_ipn/test (stranger_eval). Training: train --extra ... data/clips_ipn/train:400
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from canvas_app.learning.dataset import save_clip

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC = PROJECT_ROOT / "data" / "ipn"
OUT = PROJECT_ROOT / "data" / "clips_ipn"
VIDEO_EXT = (".avi", ".mp4", ".mov", ".mkv")

MAP = {"B0A": "point", "G05": "swipe_left", "G04": "swipe_down", "D0X": "none", "G03": "none", "G06": "none"}
PROBE = ("G05", "G06")                       # throw left / throw right decide the mirroring
WIN_S = {"point": 1.4, "swipe_left": 1.2, "swipe_down": 1.2, "none": 1.2}   # like our recordings
MAX_POINT_WINDOWS = 3                        # a pointing segment is ~7 s: a few windows of it
MAX_NONE_WINDOWS = 3
MIN_PRESENT = 0.7                            # hand visible in >= 70% of a window's frames
MARGIN_S = 0.3                               # look this far around a short (throw) segment


# ------------------------------------------------------------------ annotations
def read_annotations(ann_dir: Path) -> Tuple[Dict[str, List[Tuple[str, int, int]]], Dict[str, str]]:
    """video -> [(IPN label, first frame, last frame)] (1-based, inclusive), and video -> real hand.
    The dataset's own split (people never in both) is read by read_sets()."""
    segs: Dict[str, List[Tuple[str, int, int]]] = defaultdict(list)
    with open(ann_dir / "Annot_List.txt", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            segs[row["video"]].append((row["label"], int(row["t_start"]), int(row["t_end"])))
    hands: Dict[str, str] = {}
    meta = ann_dir / "metadata.csv"
    if meta.is_file():
        with open(meta, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                hands[row["Video Name"]] = (row.get("Hand") or "Right").strip().capitalize()
    return dict(segs), hands


def read_sets(ann_dir: Path) -> Dict[str, str]:
    """video -> "train" / "test": IPN's official split, which keeps each person on one side."""
    sets: Dict[str, str] = {}
    meta = ann_dir / "metadata.csv"
    if meta.is_file():
        with open(meta, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                sets[row["Video Name"]] = "test" if (row.get("Set") or "").strip().lower() == "test" else "train"
    return sets


def find_videos(src: Path, names: Sequence[str]) -> Dict[str, Path]:
    """Video files by name; .tgz archives of videos are unpacked next to themselves first."""
    for arc in sorted(src.rglob("*.tgz")) + sorted(src.rglob("*.tar.gz")):
        done = arc.with_name(arc.name + ".unpacked")
        if done.exists():
            continue
        with tarfile.open(arc) as tar:
            members = [m for m in tar.getmembers() if m.isfile() and m.name.lower().endswith(VIDEO_EXT)
                       and not Path(m.name).is_absolute() and ".." not in Path(m.name).parts]
            if members:
                tar.extractall(arc.parent, members=members)
        done.write_text("ok", encoding="utf-8")
    wanted = set(names)
    found: Dict[str, Path] = {}
    for p in src.rglob("*"):
        if p.suffix.lower() in VIDEO_EXT and p.stem in wanted:
            found[p.stem] = p
    return found


# ------------------------------------------------------------------ tracking (cached)
def _track_one(job: Tuple[str, str, str]) -> Tuple[str, Optional[str]]:
    name, path, cache = job
    try:
        from canvas_app.learning.import_videos import track_video
        tr = track_video(Path(path))
        np.savez_compressed(cache, lm=tr.lm, ts=tr.ts, aspect=tr.aspect, fps=tr.fps)
        return name, None
    except Exception as exc:  # noqa: BLE001 - one bad video must not stop the rest
        return name, str(exc)


def track_all(videos: Dict[str, Path], cache_dir: Path, workers: int) -> Dict[str, str]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    todo = [(n, str(p), str(cache_dir / f"{n}.npz")) for n, p in sorted(videos.items())
            if not (cache_dir / f"{n}.npz").is_file()]
    errors: Dict[str, str] = {}
    if not todo:
        return errors
    t0 = time.time()
    with mp.get_context("spawn").Pool(max(1, workers)) as pool:
        for i, (name, err) in enumerate(pool.imap_unordered(_track_one, todo), 1):
            if err:
                errors[name] = err
            if i % 10 == 0 or i == len(todo):
                print(f"  tracked {i}/{len(todo)} videos  {(time.time() - t0) / 60:.1f} min", flush=True)
    return errors


# ------------------------------------------------------------------ windows
def frame_index(ts: np.ndarray, fps_video: float, frame_1based: int) -> int:
    """Index into the tracked frames of a 1-based video frame number."""
    return int(np.clip(np.searchsorted(ts, (frame_1based - 1) / fps_video - 1e-6), 0, max(len(ts) - 1, 0)))


def present(lm: np.ndarray) -> np.ndarray:
    return ~np.isnan(lm[:, 0, 0])


def windows_for(label: str, lm: np.ndarray, ts: np.ndarray, a: int, b: int, fps: float, source: str) -> List[Tuple[int, int]]:
    """Windows (start, end) to keep from the segment [a, b] of tracked frames."""
    n = max(4, int(round(WIN_S[label] * fps)))
    ok = present(lm)
    if label == "point" or (label == "none" and source == "D0X"):
        cap = MAX_POINT_WINDOWS if label == "point" else MAX_NONE_WINDOWS
        if b - a + 1 < n:
            return []
        starts = np.linspace(a, b - n + 1, num=min(cap, max(1, (b - a + 1) // n))).astype(int)
        return [(int(s), int(s) + n) for s in starts if ok[s:s + n].mean() >= MIN_PRESENT]
    # a throw: the window with the most wrist travel around the segment
    m = int(round(MARGIN_S * fps))
    lo, hi = max(0, a - m), min(len(lm), b + 1 + m)
    if hi - lo < n:
        lo, hi = max(0, hi - n), min(len(lm), max(hi, lo + n))
    best, best_s = None, -1.0
    w = lm[:, 0, :2]
    step = np.nan_to_num(np.linalg.norm(np.diff(w, axis=0), axis=1), nan=0.0)
    for s in range(lo, max(lo, hi - n) + 1):
        if s + n > len(lm) or ok[s:s + n].mean() < MIN_PRESENT:
            continue
        travel = float(step[s:s + n - 1].sum())
        if travel > best_s:
            best, best_s = (s, s + n), travel
    return [best] if best else []


def wrist_dx(lm: np.ndarray, win: Tuple[int, int]) -> Optional[float]:
    x = lm[win[0]:win[1], 0, 0]
    x = x[~np.isnan(x)]
    if len(x) < 6:
        return None
    k = max(2, len(x) // 3)
    return float(np.mean(x[-k:]) - np.mean(x[:k]))


def decide_flip(dx_left: Sequence[float], dx_right: Sequence[float]) -> Tuple[bool, str]:
    """Un-mirrored videos (throw left moves image-right) are flipped to our selfie view."""
    ml = float(np.median(dx_left)) if dx_left else 0.0
    mr = float(np.median(dx_right)) if dx_right else 0.0
    flip = ml > 0 > mr
    clear = (ml > 0 > mr) or (ml < 0 < mr)
    return flip, (f"throw left median dx {ml:+.3f} (n={len(dx_left)}), throw right {mr:+.3f} (n={len(dx_right)})"
                  + ("" if clear else "  UNCLEAR: check by eye"))


# ------------------------------------------------------------------ main
def build(src: Path, out: Path, workers: int) -> Dict[str, object]:
    t0 = time.time()
    ann = next((p.parent for p in src.rglob("Annot_List.txt")), None)
    if ann is None:
        raise SystemExit(f"No Annot_List.txt under {src}: download the IPN Hand annotations first")
    segs, hands = read_annotations(ann)
    sets = read_sets(ann)
    videos = find_videos(src, list(segs))
    print(f"IPN Hand: {len(segs)} annotated videos, {len(videos)} video files found", flush=True)
    if not videos:
        raise SystemExit(f"No IPN video files under {src}: download the videos (.tgz) first")
    cache = src / "_tracks"
    errors = track_all(videos, cache, workers)
    tracks = {}
    for name in videos:
        f = cache / f"{name}.npz"
        if f.is_file():
            z = np.load(f)
            tracks[name] = (z["lm"].astype(np.float64), z["ts"], float(z["aspect"]), float(z["fps"]))
    # 1. mirroring from the throws
    dxl, dxr = [], []
    for name, (lm, ts, aspect, fps) in tracks.items():
        for lab, s, e in segs[name]:
            if lab in PROBE:
                a, b = frame_index(ts, 30.0, s), frame_index(ts, 30.0, e)
                for w in windows_for("swipe_left", lm, ts, a, b, fps, lab):
                    dx = wrist_dx(lm, w)
                    if dx is not None:
                        (dxl if lab == "G05" else dxr).append(dx)
    flip, why = decide_flip(dxl, dxr)
    print("Mirroring:", "FLIP" if flip else "keep", "-", why, flush=True)
    # 2. clips
    counts: Counter = Counter()
    for name, (lm, ts, aspect, fps) in sorted(tracks.items()):
        lm_s = lm.copy()
        if flip:
            lm_s[..., 0] = 1.0 - lm_s[..., 0]
        hand = hands.get(name, "Right")
        split = sets.get(name, "train")
        for k, (lab, s, e) in enumerate(segs[name]):
            ours = MAP.get(lab)
            if ours is None:
                continue
            a, b = frame_index(ts, 30.0, s), frame_index(ts, 30.0, e)
            for j, (w0, w1) in enumerate(windows_for(ours, lm_s, ts, a, b, fps, lab)):
                save_clip(out / split / ours / f"{name.replace('#', '')}_{k:03d}_{j}.npz", lm_s[w0:w1],
                          ts[w0:w1] - ts[w0], hand, ours, "ipn", aspect)
                counts[f"{split}/{ours}"] += 1
    report = {"videos": len(tracks), "tracking_errors": errors, "flip_x": flip, "mirror": why,
              "counts": dict(counts), "mapping": MAP, "minutes": round((time.time() - t0) / 60, 1)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved:", dict(counts), flush=True)
    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    global MAX_NONE_WINDOWS, MAX_POINT_WINDOWS
    p = argparse.ArgumentParser(description="IPN Hand videos -> training clips")
    p.add_argument("--src", type=Path, default=SRC)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 4) - 8))
    p.add_argument("--none-windows", type=int, default=MAX_NONE_WINDOWS,
                   help="windows per non-gesture segment (more = more relaxed hands as 'none')")
    p.add_argument("--point-windows", type=int, default=MAX_POINT_WINDOWS, help="windows per pointing segment")
    a = p.parse_args(argv)
    MAX_NONE_WINDOWS, MAX_POINT_WINDOWS = a.none_windows, a.point_windows
    build(a.src, a.out, a.workers)


if __name__ == "__main__":
    main()
