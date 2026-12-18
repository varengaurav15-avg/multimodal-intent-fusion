"""Extract hand-landmark clips from the 20BN Jester dataset for pre-training.

Jester: ~148k short webcam videos (12 fps, 100 px high JPEG frames) of 27 hand gestures by
~1,300 different people. That variety of people is the point: it teaches the model what a
swipe looks like across many hands, so it generalises to strangers.

Usage (laptop):  python -m canvas_app.learning.jester_extract --workers 14
  reads   data/jester/20bnjester-v1-00, -01, -02  (one tar.gz split in 3; streamed, never unpacked)
          data/jester/jester-labels                (zip of train.csv / validation.csv)
  writes  data/clips_jester/<split>/<label>/<video_id>.npz   (same format as our own clips)
          data/clips_jester/meta.json                       (counts, mirroring decision, timing)

Class mapping (only gestures that match ours, plus safe negatives):
  Swiping Left -> swipe_left        Swiping Down -> swipe_down
  none (capped): Doing other things, No gesture, Swiping Up, Swiping Right, Pushing Hand Away,
        Pulling Hand In, Drumming Fingers, Stop Sign, Zooming In/Out With Full Hand,
        Thumb Up, Thumb Down
  skipped (too close to our own gestures to be safe negatives): Turning Hand (counter)clockwise
        (~loop), Shaking Hand (~wave), Rolling Hand Forward/Backward (~loop), all "Two Fingers"
        gestures (~peace / pinch)

Mirroring: our camera view is mirrored (selfie), so a swipe to the user's LEFT moves the hand
toward image-LEFT. Jester's orientation is not documented, so it is MEASURED: after extraction,
the median wrist motion of "Swiping Left" clips decides whether every clip is flipped. The
decision and its evidence are written to meta.json.
"""
from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import os
import random
import re
import tarfile
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
JESTER_DIR = PROJECT_ROOT / "data" / "jester"
OUT_DIR = PROJECT_ROOT / "data" / "clips_jester"
FPS = 12.0
WINDOW_FRAMES = 15                     # ~1.25 s, like our swipe windows
UPSCALE = 3.0                          # 100 px frames are too small for the hand detector

POSITIVE = {"Swiping Left": "swipe_left", "Swiping Down": "swipe_down"}
NEGATIVE = ["Doing other things", "No gesture", "Swiping Up", "Swiping Right", "Pushing Hand Away",
            "Pulling Hand In", "Drumming Fingers", "Stop Sign", "Zooming In With Full Hand",
            "Zooming Out With Full Hand", "Thumb Up", "Thumb Down"]
NEG_CAP = {"Doing other things": 2500, "No gesture": 2500}
NEG_CAP_DEFAULT = 900
MIRROR_PROBE = ("Swiping Left", "Swiping Right")
# Second pass (--set more, 16 Dec): the rest of Jester that matches our gestures, uncapped, into its
# own folder so training can test each mapping on held-out people before trusting it.
MORE = {"Shaking Hand": "wave", "Turning Hand Clockwise": "loop", "Turning Hand Counterclockwise": "loop"}
MORE_OUT_DIR = PROJECT_ROOT / "data" / "clips_jester_more"
LABEL_WINDOW = {"wave": 22, "loop": 22}      # ~1.8 s, like our wave / loop recordings (swipes 1.25 s)


# ------------------------------------------------------------------ labels / selection
def read_labels(path: Path) -> Dict[str, Tuple[str, str]]:
    """video id -> (split, class name) for the labelled splits."""
    out: Dict[str, Tuple[str, str]] = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            split = {"train.csv": "train", "validation.csv": "val"}.get(Path(name).name)
            if split is None:
                continue
            for line in z.read(name).decode("utf-8").splitlines():
                if ";" in line:
                    vid, cls = line.split(";", 1)
                    out[vid.strip()] = (split, cls.strip())
    return out


def select(labels: Dict[str, Tuple[str, str]], seed: int = 0, pos_cap: Optional[int] = None,
           which: str = "base") -> Dict[str, Tuple[str, str, str]]:
    """video id -> (split, jester class, our label)."""
    rng = random.Random(seed)
    by_cls: Dict[str, List[str]] = defaultdict(list)
    for vid, (_, cls) in labels.items():
        by_cls[cls].append(vid)
    chosen: Dict[str, Tuple[str, str, str]] = {}
    if which == "more":
        for cls, ours in MORE.items():
            vids = sorted(by_cls.get(cls, []))
            rng.shuffle(vids)
            for v in vids[:pos_cap] if pos_cap else vids:
                chosen[v] = (labels[v][0], cls, ours)
        return chosen
    for cls, ours in POSITIVE.items():
        vids = sorted(by_cls.get(cls, []))
        rng.shuffle(vids)
        for v in vids[:pos_cap] if pos_cap else vids:
            chosen[v] = (labels[v][0], cls, ours)
    for cls in NEGATIVE:
        vids = sorted(by_cls.get(cls, []))
        rng.shuffle(vids)
        for v in vids[: NEG_CAP.get(cls, NEG_CAP_DEFAULT)]:
            chosen[v] = (labels[v][0], cls, "none")
    return chosen


# ------------------------------------------------------------------ streaming the split tar.gz
class ConcatReader(io.RawIOBase):
    """Reads several files back to back as one stream (the three Jester parts)."""

    def __init__(self, paths: List[Path]) -> None:
        self.paths, self.i, self.f = list(paths), 0, None
        self.total = sum(p.stat().st_size for p in paths)
        self.done = 0

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        while self.i < len(self.paths):
            if self.f is None:
                self.f = open(self.paths[self.i], "rb")
            n = self.f.readinto(b)
            if n:
                self.done += n
                return n
            self.f.close()
            self.f, self.i = None, self.i + 1
        return 0


def iter_videos(parts: List[Path], wanted: Dict[str, object], reader_out: Dict[str, ConcatReader]
                ) -> Iterator[Tuple[str, List[bytes]]]:
    """Yield (video_id, [jpeg bytes in frame order]) for wanted videos, streaming the archive."""
    raw = ConcatReader(parts)
    reader_out["reader"] = raw
    stream = io.BufferedReader(raw, buffer_size=8 << 20)
    cur, frames = None, []
    with tarfile.open(fileobj=stream, mode="r|gz") as tar:
        for m in tar:
            if not m.isfile():
                continue
            parts_ = m.name.split("/")
            if len(parts_) < 2:
                continue
            vid, fname = parts_[-2], parts_[-1]
            if vid != cur:
                if cur is not None and frames:
                    yield cur, [b for _, b in sorted(frames)]
                cur, frames = vid, []
            if vid in wanted:
                f = tar.extractfile(m)
                if f is not None:
                    num = int(re.sub(r"\D", "", fname) or 0)
                    frames.append((num, f.read()))
        if cur is not None and frames:
            yield cur, [b for _, b in sorted(frames)]


# ------------------------------------------------------------------ worker (one per process)
_landmarker_opts = None


def _init_worker(model_path: str) -> None:
    global _landmarker_opts
    os.environ.setdefault("GLOG_minloglevel", "2")
    import mediapipe as mp_  # noqa: F401
    import mediapipe as mpl
    _landmarker_opts = mpl.tasks.vision.HandLandmarkerOptions(
        base_options=mpl.tasks.BaseOptions(model_asset_path=model_path),
        running_mode=mpl.tasks.vision.RunningMode.VIDEO, num_hands=1,
        min_hand_detection_confidence=0.4, min_hand_presence_confidence=0.4, min_tracking_confidence=0.4)


def process_video(job: Tuple[str, List[bytes]]) -> Dict[str, object]:
    import cv2
    import mediapipe as mpl
    vid, jpgs = job
    lms, labels, aspect = [], [], 1.0
    with mpl.tasks.vision.HandLandmarker.create_from_options(_landmarker_opts) as lm:
        for i, b in enumerate(jpgs):
            img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                lms.append(np.full((21, 3), np.nan, np.float32))
                continue
            h, w = img.shape[:2]
            aspect = w / h
            img = cv2.resize(img, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)
            rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            res = lm.detect_for_video(mpl.Image(image_format=mpl.ImageFormat.SRGB, data=rgb),
                                      int(i * 1000 / FPS) + 1)
            if res.hand_landmarks:
                lms.append(np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]], np.float32))
                labels.append(res.handedness[0][0].category_name.lower())
            else:
                lms.append(np.full((21, 3), np.nan, np.float32))
    arr = np.stack(lms) if lms else np.zeros((0, 21, 3), np.float32)
    mp_label = Counter(labels).most_common(1)[0][0] if labels else "right"
    return {"vid": vid, "landmarks": arr, "mp_label": mp_label, "aspect": aspect,
            "detected": float(np.mean(~np.isnan(arr[:, 0, 0]))) if len(arr) else 0.0}


# ------------------------------------------------------------------ segment + save
def active_window(lm: np.ndarray, n: int = WINDOW_FRAMES, rng: Optional[random.Random] = None,
                  random_pick: bool = False, min_detect: float = 0.6) -> Optional[Tuple[int, int]]:
    """Pick the window to keep. The hand is usually only visible DURING the gesture, so detection
    is judged inside the window, not over the whole video. Gestures: the window with the most
    wrist travel. none: a random window. Returns None if no window has the hand >= min_detect."""
    T = len(lm)
    det = ~np.isnan(lm[:, 0, 0])
    if T <= n:
        return (0, T) if T and det.mean() >= min_detect else None
    starts = [s for s in range(0, T - n + 1) if det[s:s + n].mean() >= min_detect]
    if not starts:
        return None
    if random_pick:
        s = (rng or random).choice(starts)
        return s, s + n
    w = lm[:, 0, :2]
    step = np.nan_to_num(np.linalg.norm(np.diff(w, axis=0), axis=1), nan=0.0)
    s = max(starts, key=lambda k: step[k:k + n - 1].sum())
    return s, s + n


def wrist_dx(lm: np.ndarray) -> Optional[float]:
    w = lm[:, 0, 0]
    ok = ~np.isnan(w)
    if ok.sum() < 6:
        return None
    w = w[ok]
    k = max(2, len(w) // 3)
    return float(np.mean(w[-k:]) - np.mean(w[:k]))


def save(path: Path, lm: np.ndarray, handed: str, label: str, aspect: float, source: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ts = np.arange(len(lm), dtype=np.float64) / FPS
    np.savez_compressed(path, landmarks=lm.astype(np.float32), timestamps=ts, handedness=handed.capitalize(),
                        label=label, user="jester", aspect=float(aspect), source_class=source)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 4) - 4))
    ap.add_argument("--limit", type=int, default=0, help="stop after N wanted videos (quick test)")
    ap.add_argument("--pos-cap", type=int, default=0)
    ap.add_argument("--out", default=None, help="default data/clips_jester (base) or data/clips_jester_more")
    ap.add_argument("--set", dest="which", choices=["base", "more"], default="base",
                    help="base: swipes + negatives; more: Shaking Hand -> wave, Turning Hand -> loop")
    args = ap.parse_args()
    if args.out is None:
        args.out = str(MORE_OUT_DIR if args.which == "more" else OUT_DIR)

    parts = sorted(JESTER_DIR.glob("20bnjester-v1-0[0-9]"))
    if len(parts) < 3:
        raise SystemExit(f"Expected 3 Jester parts in {JESTER_DIR}, found {len(parts)}")
    labels = read_labels(JESTER_DIR / "jester-labels")
    wanted = select(labels, pos_cap=args.pos_cap or None, which=args.which)
    out = Path(args.out)
    raw_dir = out / "_raw"                       # landmarks before the mirroring decision
    done = {p.stem for p in raw_dir.rglob("*.npz")} if raw_dir.is_dir() else set()
    todo = {v: x for v, x in wanted.items() if v not in done}
    print(f"Jester: {len(labels)} labelled videos, {len(wanted)} selected, {len(done)} already done, "
          f"{len(todo)} to process with {args.workers} workers")
    print("Selected:", dict(Counter(x[2] for x in wanted.values())))
    model = str(PROJECT_ROOT / "models" / "hand_landmarker.task")
    t0 = time.time()
    holder: Dict[str, ConcatReader] = {}
    n = 0
    if todo:
        import threading
        in_flight = threading.BoundedSemaphore(args.workers * 16)   # backpressure: Pool.imap reads ahead

        def bounded():
            for item in iter_videos(parts, todo, holder):
                in_flight.acquire()
                yield item

        with mp.get_context("spawn").Pool(args.workers, initializer=_init_worker, initargs=(model,)) as pool:
            for res in pool.imap_unordered(process_video, bounded(), chunksize=2):
                in_flight.release()
                split, cls, ours = todo[res["vid"]]
                p = raw_dir / split / ours / f"{res['vid']}.npz"
                p.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(p, landmarks=res["landmarks"], mp_label=res["mp_label"],
                                    aspect=res["aspect"], source_class=cls, detected=res["detected"])
                n += 1
                if n % 200 == 0:
                    r = holder.get("reader")
                    frac = r.done / r.total if r else 0
                    el = time.time() - t0
                    print(f"  {n}/{len(todo)} videos  archive {frac * 100:5.1f}%  {el / 60:5.1f} min  "
                          f"({n / max(el, 1):.1f} videos/s)", flush=True)
                if args.limit and n >= args.limit:
                    pool.terminate()
                    break
    finalize(raw_dir, out, time.time() - t0)


def finalize(raw_dir: Path, out: Path, seconds: float = 0.0) -> Dict[str, object]:
    """Decide mirroring from the swipe direction, then write final clips in our convention."""
    left_dx, right_dx = [], []
    files = sorted(raw_dir.rglob("*.npz"))
    for f in files:
        z = np.load(f, allow_pickle=False)
        cls = str(z["source_class"])
        if cls in MIRROR_PROBE:
            lm = z["landmarks"]
            win = active_window(lm)
            dx = wrist_dx(lm[win[0]:win[1]]) if win else None
            if dx is not None:
                (left_dx if cls == "Swiping Left" else right_dx).append(dx)
    med_l = float(np.median(left_dx)) if left_dx else 0.0
    med_r = float(np.median(right_dx)) if right_dx else 0.0
    # Ours: swiping to the user's left moves the hand toward image-left (dx < 0).
    flip = med_l > 0 and med_r < 0
    unclear = not ((med_l > 0 > med_r) or (med_l < 0 < med_r))
    if not left_dx and not right_dx and (OUT_DIR / "meta.json").is_file():
        # no swipes in this pass (--set more): same archive, so the same decision as the base pass
        flip = bool(json.loads((OUT_DIR / "meta.json").read_text(encoding="utf-8")).get("flip_x", False))
        unclear = False
    print(f"Mirroring check: median wrist dx  Swiping Left {med_l:+.3f} (n={len(left_dx)}), "
          f"Swiping Right {med_r:+.3f} (n={len(right_dx)})  ->  {'FLIP' if flip else 'keep'}"
          + ("  (UNCLEAR: check by eye!)" if unclear else ""))
    rng = random.Random(0)
    counts: Counter = Counter()
    low_detect = 0
    for f in files:
        z = np.load(f, allow_pickle=False)
        lm = z["landmarks"].copy()
        split, ours = f.parent.parent.name, f.parent.name
        win = active_window(lm, n=LABEL_WINDOW.get(ours, WINDOW_FRAMES), rng=rng, random_pick=(ours == "none"))
        if win is None:
            low_detect += 1                        # hand never visible long enough
            continue
        cls, mp_label = str(z["source_class"]), str(z["mp_label"])
        if flip:
            lm[..., 0] = 1.0 - lm[..., 0]
            handed = mp_label                      # labels are right for the un-mirrored original
        else:
            handed = "left" if mp_label == "right" else "right"
        save(out / split / ours / f.name, lm[win[0]:win[1]], handed, ours, float(z["aspect"]), cls)
        counts[f"{split}/{ours}"] += 1
    meta = {"flip_x": flip, "mirror_unclear": unclear, "median_dx_swiping_left": med_l,
            "median_dx_swiping_right": med_r, "n_probe": [len(left_dx), len(right_dx)],
            "counts": dict(counts), "dropped_low_detection": low_detect, "window_frames": WINDOW_FRAMES,
            "fps": FPS, "upscale": UPSCALE, "minutes": round(seconds / 60, 1),
            "positive": POSITIVE, "negative": NEGATIVE, "more": MORE, "label_window": LABEL_WINDOW}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Saved:", dict(counts), f"(dropped {low_detect}: hand visible in <60% of every 1.25 s window)")
    return meta


if __name__ == "__main__":
    main()
