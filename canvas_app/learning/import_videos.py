"""Import gesture videos filmed by volunteers (the filming guide sent to friends, 13 Dec).

Each person films one video per gesture: 10 reps with the right hand, then 10 with the left, the hand
dropped to the lap (out of view) between reps; plus a one-minute "nothing" video of natural movement.

    data/videos/<person>/point.mp4, pinch.mp4, swipe_down.mp4, peace.mp4, loop.mp4, swipe_left.mp4,
                         fist.mp4, wave.mp4, nothing.mp4      (any case; "pinch (1).MOV", "3_loop.mp4" work)

    python -m canvas_app.learning.import_videos --src data\\videos [--person anna] [--dry-run]

What it does, per video:
  1. MediaPipe Hand Landmarker (the same model as the live system) on every frame (max 30 fps, max
     1280 px wide), up to 2 hands; the gesturing hand = the one higher in the picture.
  2. Reps = stretches with a hand in view (gaps up to 0.25 s bridged, at least 0.4 s long).
  3. Raising the hand into view and dropping it to the lap are trimmed off (they would teach the
     model that every gesture ends in a downward swipe), then a window of the recorder's length for
     that gesture (recording/recorder.py WINDOW_S) is picked inside the rep: the steadiest stretch for
     held gestures (point, peace, fist), the most movement for the moving ones.
  4. "nothing": 1.2 s windows every 0.6 s wherever a hand is in view (as the recorder does).
  5. Mirroring: our clips are in selfie view (mirrored, as the live camera shows them). A video is
     judged un-mirrored when the swipe_left reps move image-RIGHT (Jester check, HANDOFF section 3)
     or, failing that, when MediaPipe calls the first half of the reps "Right" (the guide says right
     hand first) - MediaPipe labels assume an un-mirrored image. Un-mirrored videos are flipped.
     Handedness stored = the person's real hand.
  6. Clips are saved like recorded takes (learning/dataset.py save_clip) under data/clips/vid_<person>/.
  7. Stranger test BEFORE retraining: every new clip is replayed through the live recogniser with the
     active model (learning/live_eval.py). These people were never trained on, so this is an honest
     measure of how the current model does on new people. Report: results/import/<person>.json.

Videos contain faces: only landmarks are kept. The videos are never copied or committed; delete them
after the import (--delete-videos, only after a successful import of that person).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from canvas_app.learning.dataset import CLASS_TO_INDEX, save_clip

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".3gp", ".wmv"}
MAX_FPS = 30.0
MAX_WIDTH = 1280
GAP_S = 0.25                 # a hand lost this briefly is still the same rep
MIN_REP_S = 0.4
MAX_MISSING = 0.3            # same rule as the recorder
NONE_WINDOW_S, NONE_STRIDE_S = 1.2, 0.6
SETTLE = 0.08                # wrist this far below its working height (image fraction) = raising / dropping
PINCH_CLOSED = 0.35          # thumb-index tip distance in hand lengths: pinched

# file name words -> class (frozen class names, common/vocabulary.py)
NAME_TO_LABEL = {"point": "point", "pointing": "point", "pinch": "pinch_drag", "pinch_drag": "pinch_drag",
                 "pinchdrag": "pinch_drag", "drag": "pinch_drag", "swipe_down": "swipe_down",
                 "swipedown": "swipe_down", "down": "swipe_down", "peace": "peace", "v": "peace",
                 "loop": "loop", "circle": "loop", "swipe_left": "swipe_left", "swipeleft": "swipe_left",
                 "left": "swipe_left", "fist": "fist", "wave": "wave", "nothing": "none", "none": "none",
                 "idle": "none", "natural": "none"}
STATIC = {"point", "peace", "fist"}


def label_of(path: Path) -> Optional[str]:
    """Gesture from a file name: "Swipe Down (2).MOV" -> swipe_down, "3_pinch.mp4" -> pinch_drag."""
    stem = re.sub(r"\(\d+\)|\d+", " ", path.stem.lower())
    stem = re.sub(r"[^a-z]+", "_", stem).strip("_")
    if stem in NAME_TO_LABEL:
        return NAME_TO_LABEL[stem]
    joined = stem.replace("_", "")
    if joined in NAME_TO_LABEL:
        return NAME_TO_LABEL[joined]
    words = [w for w in stem.split("_") if w]
    for a, b in zip(words, words[1:]):                  # "swipe_down_video" -> swipe_down
        if f"{a}_{b}" in NAME_TO_LABEL:
            return NAME_TO_LABEL[f"{a}_{b}"]
    hits = {NAME_TO_LABEL[w] for w in words if w in NAME_TO_LABEL and w not in ("left", "down", "v")}
    return hits.pop() if len(hits) == 1 else None


# ------------------------------------------------------------------ 1. hand tracking
@dataclass
class Track:
    lm: np.ndarray                    # (T, 21, 3) raw image coords (as filmed), NaN where no hand
    mp_label: List[Optional[str]]     # MediaPipe handedness per frame ("left"/"right"), as if un-mirrored
    ts: np.ndarray                    # (T,) seconds
    aspect: float                     # width / height
    fps: float


def track_video(path: Path, model: Optional[Path] = None) -> Track:
    import cv2
    import mediapipe as mp
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path.name} (format not supported?)")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fps = fps if 5.0 <= fps <= 240.0 else 30.0
    step = max(1, int(round(fps / MAX_FPS)))
    model = model or PROJECT_ROOT / "models" / "hand_landmarker.task"
    opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)
    lms, labels, ts = [], [], []
    aspect, i = 16 / 9, 0
    with mp.tasks.vision.HandLandmarker.create_from_options(opts) as det:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step:
                i += 1
                continue
            h, w = frame.shape[:2]
            aspect = w / h
            if w > MAX_WIDTH:
                frame = cv2.resize(frame, (MAX_WIDTH, int(round(h * MAX_WIDTH / w))), interpolation=cv2.INTER_AREA)
            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            t = i / fps
            res = det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(t * 1000) + 1)
            best, best_y, lab = None, np.inf, None
            for k, hand in enumerate(res.hand_landmarks or []):
                pts = np.array([[p.x, p.y, p.z] for p in hand], np.float32)
                if pts[0, 1] < best_y:                 # the raised hand is the gesturing one
                    best, best_y = pts, pts[0, 1]
                    lab = res.handedness[k][0].category_name.lower() if res.handedness else None
            lms.append(best if best is not None else np.full((21, 3), np.nan, np.float32))
            labels.append(lab)
            ts.append(t)
            i += 1
    cap.release()
    lm = np.stack(lms) if lms else np.zeros((0, 21, 3), np.float32)
    return Track(lm, labels, np.asarray(ts, np.float64), float(aspect), fps / step)


# ------------------------------------------------------------------ 2-4. reps and windows
def present(lm: np.ndarray) -> np.ndarray:
    return ~np.isnan(lm[:, 0, 0]) if len(lm) else np.zeros(0, bool)


def find_reps(ts: np.ndarray, pres: np.ndarray, gap_s: float = GAP_S, min_s: float = MIN_REP_S) -> List[Tuple[int, int]]:
    """[start, end) frame ranges where a hand is in view; short losses bridged."""
    reps: List[Tuple[int, int]] = []
    start, last = -1, -1
    for k in range(len(pres)):
        if not pres[k]:
            continue
        if start < 0:
            start = k
        elif ts[k] - ts[last] > gap_s:
            reps.append((start, last + 1))
            start = k
        last = k
    if start >= 0:
        reps.append((start, last + 1))
    return [(a, b) for a, b in reps if ts[b - 1] - ts[a] >= min_s]


def core(lm: np.ndarray, a: int, b: int) -> Tuple[int, int]:
    """The part of a rep between raising the hand into view and dropping it to the lap."""
    y = lm[a:b, 0, 1]
    ok = ~np.isnan(y)
    if ok.sum() < 4:
        return a, b
    n = b - a
    mid = y[int(0.2 * n):max(int(0.8 * n), int(0.2 * n) + 1)]
    mid = mid[~np.isnan(mid)]
    work = float(np.median(mid)) if len(mid) else float(np.nanmedian(y))
    settled = np.where(ok & (y <= work + SETTLE))[0]
    if len(settled) == 0:
        return a, b
    return a + int(settled[0]), a + int(settled[-1]) + 1


def _hand_len(lm: np.ndarray, aspect: float) -> float:
    d = np.linalg.norm((lm[:, 9, :2] - lm[:, 0, :2]) * [aspect, 1.0], axis=1)
    d = d[~np.isnan(d)]
    return float(np.median(d)) if len(d) else 0.1


def _score(label: str, w: np.ndarray, aspect: float) -> float:
    """How well a window shows the gesture (higher = better)."""
    A = np.array([aspect, 1.0])
    s = _hand_len(w, aspect)
    def path(pts):
        p = pts[~np.isnan(pts[:, 0])] * A
        return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) / s if len(p) > 1 else 0.0
    if label in STATIC:
        return -path(w[:, 0, :2]) - path(w[:, 8, :2])
    if label == "loop":
        return path(w[:, 8, :2] - w[:, 0, :2]) + path(w[:, 8, :2])
    if label == "pinch_drag":
        d = np.linalg.norm((w[:, 4, :2] - w[:, 8, :2]) * A, axis=1) / s
        return float(np.nanmean(d < PINCH_CLOSED)) * 10.0 + path(w[:, 0, :2])
    if label == "swipe_left":
        x = w[:, 0, 0][~np.isnan(w[:, 0, 0])]
        return float(abs(x[-1] - x[0])) * aspect / s if len(x) > 1 else 0.0
    return path(w[:, 0, :2])                             # wave, swipe_down: the most wrist travel


def pick_window(label: str, lm: np.ndarray, ts: np.ndarray, a: int, b: int, win_s: float,
                aspect: float) -> Optional[Tuple[int, int]]:
    """Window of win_s seconds inside rep [a, b) showing the gesture best (None if the hand is missing)."""
    c0, c1 = core(lm, a, b)
    if label == "swipe_down":
        c1 = b                                           # the flick down runs straight into the drop
    n = max(2, int(round(win_s / max(np.median(np.diff(ts[a:b])) if b - a > 1 else 1 / 30, 1e-3))))
    if c1 - c0 < n:                                       # short core: widen to the window, inside the rep
        mid = (c0 + c1) // 2
        c0, c1 = max(a, mid - n // 2), min(b, max(a, mid - n // 2) + n)
    best, best_s = None, -np.inf
    for s0 in range(c0, max(c0, c1 - n) + 1):
        w = lm[s0:s0 + n]
        if len(w) < 2 or np.isnan(w[:, 0, 0]).mean() > MAX_MISSING:
            continue
        sc = _score(label, w, aspect)
        if sc > best_s:
            best, best_s = (s0, s0 + len(w)), sc
    return best


def none_windows(lm: np.ndarray, ts: np.ndarray) -> List[Tuple[int, int]]:
    out = []
    t0 = ts[0] if len(ts) else 0.0
    while len(ts) and t0 + NONE_WINDOW_S <= ts[-1] + 1e-6:
        a = int(np.searchsorted(ts, t0))
        b = int(np.searchsorted(ts, t0 + NONE_WINDOW_S))
        if b - a >= 8 and np.isnan(lm[a:b, 0, 0]).mean() <= MAX_MISSING:
            out.append((a, b))
        t0 += NONE_STRIDE_S
    return out


# ------------------------------------------------------------------ 5. mirroring + handedness
def swipe_dx(lm: np.ndarray, aspect: float, windows: Sequence[Tuple[int, int]]) -> Optional[float]:
    """Median horizontal wrist travel of swipe_left windows, in hand lengths (raw image coords)."""
    dx = []
    for a, b in windows:
        x = lm[a:b, 0, 0]
        x = x[~np.isnan(x)]
        if len(x) >= 4:
            k = max(2, len(x) // 3)
            dx.append((np.mean(x[-k:]) - np.mean(x[:k])) * aspect / _hand_len(lm[a:b], aspect))
    return float(np.median(dx)) if dx else None


def order_vote(labels_per_rep: Sequence[Optional[str]]) -> int:
    """+1 if MediaPipe called the first half "right" and the second half "left" (= un-mirrored video, the
    guide says right hand first), -1 for the opposite (mirrored), 0 if unclear."""
    labs = [l for l in labels_per_rep if l in ("left", "right")]
    if len(labs) < 4:
        return 0
    h = len(labs) // 2
    first, second = Counter(labs[:h]).most_common(1)[0][0], Counter(labs[h:]).most_common(1)[0][0]
    if first == second:
        return 0
    return 1 if first == "right" else -1


def decide_mirror(swipe: Optional[float], votes: Sequence[int]) -> Tuple[bool, str]:
    """Is the video UN-mirrored (needs flipping)? With the reason."""
    if swipe is not None and abs(swipe) >= 0.3:
        flip = swipe > 0                                  # swipe to the person's left moved image-right
        v = sum(votes)
        note = "" if v == 0 or (v > 0) == flip else " (hand order disagrees: check the videos)"
        return flip, f"swipe_left moved image-{'right' if flip else 'left'} ({swipe:+.2f}){note}"
    v = sum(votes)
    if v != 0:
        return v > 0, f"hand order vote {v:+d} (right hand first = {'un-mirrored' if v > 0 else 'mirrored'})"
    return True, "no evidence: assumed un-mirrored (most camera apps save un-mirrored video)"


def to_selfie(lm: np.ndarray, flip: bool) -> np.ndarray:
    out = lm.copy()
    if flip:
        out[..., 0] = 1.0 - out[..., 0]
    return out


def real_hand(mp_labels: Sequence[Optional[str]], flip: bool) -> Optional[str]:
    """The person's real hand from MediaPipe's per-frame labels (which assume an un-mirrored image)."""
    labs = [l for l in mp_labels if l in ("left", "right")]
    if not labs:
        return None
    lab = Counter(labs).most_common(1)[0][0]
    if flip:                                              # un-mirrored video: MediaPipe's label is right
        return lab.capitalize()
    return "Left" if lab == "right" else "Right"


# ------------------------------------------------------------------ one person
@dataclass
class VideoResult:
    file: str
    label: str
    reps: int = 0
    kept: int = 0
    hands: Dict[str, int] = field(default_factory=dict)
    note: str = ""


def import_person(folder: Path, out_root: Path, user: str, dry_run: bool = False,
                  tracker=track_video, log=print) -> Dict[str, Any]:
    from canvas_app.recording.recorder import WINDOW_S
    videos = sorted(p for p in folder.iterdir() if p.suffix.lower() in VIDEO_EXT)
    tracks: Dict[Path, Tuple[str, Track]] = {}
    results: List[VideoResult] = []
    for v in videos:
        label = label_of(v)
        if label is None:
            results.append(VideoResult(v.name, "?", note="file name is not a gesture name: skipped"))
            continue
        t0 = time.perf_counter()
        try:
            tr = tracker(v)
        except Exception as exc:  # noqa: BLE001 - one bad file never stops the import
            results.append(VideoResult(v.name, label, note=f"could not read: {exc}"))
            continue
        tracks[v] = (label, tr)
        log(f"  {v.name}: {len(tr.ts)} frames, hand in view {present(tr.lm).mean():.0%}, "
            f"{time.perf_counter() - t0:.0f} s")
    # windows per video (in raw coords), then one mirroring decision for the whole person
    plan: Dict[Path, List[Tuple[int, int]]] = {}
    votes: List[int] = []
    swipe = None
    for v, (label, tr) in tracks.items():
        if label == "none":
            plan[v] = none_windows(tr.lm, tr.ts)
            continue
        reps = find_reps(tr.ts, present(tr.lm))
        wins = [w for w in (pick_window(label, tr.lm, tr.ts, a, b, WINDOW_S[label], tr.aspect) for a, b in reps) if w]
        plan[v] = wins
        votes.append(order_vote([Counter(l for l in tr.mp_label[a:b] if l).most_common(1)[0][0]
                                 if any(tr.mp_label[a:b]) else None for a, b in reps]))
        if label == "swipe_left":
            swipe = swipe_dx(tr.lm, tr.aspect, wins)
        results.append(VideoResult(v.name, label, reps=len(reps)))
    flip, why = decide_mirror(swipe, votes)
    log(f"  mirroring: {'flip (un-mirrored video)' if flip else 'keep (mirrored video)'}: {why}")
    saved: List[Path] = []
    by_name = {r.file: r for r in results}
    for v, (label, tr) in tracks.items():
        r = by_name.get(v.name) or VideoResult(v.name, label, reps=len(plan[v]))
        if v.name not in by_name:
            results.append(r)
        lm = to_selfie(tr.lm, flip)
        for k, (a, b) in enumerate(plan[v]):
            hand = real_hand(tr.mp_label[a:b], flip)
            if hand is None:
                continue
            r.kept += 1
            r.hands[hand] = r.hands.get(hand, 0) + 1
            if dry_run:
                continue
            path = out_root / user / label / f"{v.stem}_{k:03d}_{hand.lower()}.npz"
            save_clip(path, lm[a:b], tr.ts[a:b] - tr.ts[a], hand, label, user, tr.aspect)
            saved.append(path)
    return {"user": user, "mirror_flip": flip, "mirror_reason": why, "saved": [str(p) for p in saved],
            "videos": [r.__dict__ for r in results]}


def stranger_test(paths: Sequence[str]) -> Dict[str, Any]:
    """Replay the new clips through the live recogniser with the active model (never trained on them)."""
    from canvas_app.learning.dataset import RawClip
    from canvas_app.learning.live_eval import replay
    from canvas_app.learning.recognizer import GestureRecognizer
    try:
        active = json.loads((PROJECT_ROOT / "models" / "gesture" / "active.json").read_text())["name"]
        rec = GestureRecognizer(active)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"no gesture model: {exc}"}
    per: Dict[str, Counter] = {}
    for p in paths:
        z = np.load(p, allow_pickle=False)
        raw = RawClip(np.asarray(z["landmarks"], np.float64)[..., :2], np.asarray(z["timestamps"], np.float64),
                      str(z["handedness"]), str(z["label"]), float(z["aspect"]))
        got = replay(rec, raw)
        c = per.setdefault(raw.label, Counter())
        c["n"] += 1
        c["right" if got == raw.label else ("nothing" if got is None else "wrong")] += 1
        if got not in (None, raw.label):
            c[f"as_{got}"] += 1
    out: Dict[str, Any] = {lab: dict(c) for lab, c in sorted(per.items())}
    g = [c for lab, c in per.items() if lab != "none"]
    n = sum(c["n"] for c in g)
    if n:
        out["_gestures"] = {"recall": round(sum(c["right"] for c in g) / n, 3),
                            "wrong": round(sum(c["wrong"] for c in g) / n, 3), "n": n}
    if "none" in per:
        c = per["none"]
        out["_none"] = {"false_fire": round((c["n"] - c["nothing"]) / c["n"], 3), "n": c["n"]}
    out["_model"] = active
    return out


def person_id(name: str) -> str:
    return "vid_" + (re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "person")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(PROJECT_ROOT / "data" / "videos"), help="one folder per person")
    ap.add_argument("--person", default=None, help="only this person's folder")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data" / "clips"))
    ap.add_argument("--dry-run", action="store_true", help="find reps and report, save nothing")
    ap.add_argument("--replace", action="store_true", help="re-import a person already imported")
    ap.add_argument("--delete-videos", action="store_true",
                    help="delete each person's videos after their clips are saved (privacy promise)")
    args = ap.parse_args(argv)
    src, out = Path(args.src), Path(args.out)
    if not src.is_dir():
        print(f"No folder {src}. Put each person's videos in {src}\\<name>\\ and run again.")
        return 1
    folders = [d for d in sorted(src.iterdir()) if d.is_dir() and (args.person is None or d.name == args.person)]
    if not folders:
        print(f"No person folders in {src}.")
        return 1
    report_dir = PROJECT_ROOT / "results" / "import"
    report_dir.mkdir(parents=True, exist_ok=True)
    for d in folders:
        user = person_id(d.name)
        if (out / user).exists() and not args.replace and not args.dry_run:
            print(f"{d.name}: already imported as {user} (use --replace to redo). Skipped.")
            continue
        print(f"{d.name} -> {user}")
        if args.replace and (out / user).exists() and not args.dry_run:
            for f in (out / user).rglob("*.npz"):
                f.unlink()
        res = import_person(d, out, user, args.dry_run)
        for v in res["videos"]:
            print(f"  {v['file']:28s} {v['label']:11s} reps {v['reps']:3d}  kept {v['kept']:3d}  "
                  f"{' '.join(f'{h} {n}' for h, n in sorted(v['hands'].items()))}  {v['note']}")
        if res["saved"]:
            res["stranger_test"] = stranger_test(res["saved"])
            st = res["stranger_test"]
            if "_gestures" in st:
                print(f"  current model on this new person: gestures recognised {st['_gestures']['recall']:.0%}, "
                      f"wrong {st['_gestures']['wrong']:.0%} (n={st['_gestures']['n']})"
                      + (f", false fire on 'nothing' {st['_none']['false_fire']:.0%}" if "_none" in st else ""))
        (report_dir / f"{user}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        if args.delete_videos and res["saved"] and not args.dry_run:
            for v in d.iterdir():
                if v.suffix.lower() in VIDEO_EXT:
                    v.unlink()
            print(f"  videos of {d.name} deleted (landmarks kept).")
    print("Done. Next: tools\\train_all.bat (or the final cnn recipe) to train on the new people.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
