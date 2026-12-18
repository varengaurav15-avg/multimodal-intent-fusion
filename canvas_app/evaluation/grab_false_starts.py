"""How often would the two-hand grab start by accident? (17 Dec)

The grab needs BOTH hands open, raised and still for ENGAGE_S. Public recordings of strangers with
both hands tracked don't exist here (IPN Hand's tracks and all our clips follow one hand), so this
measures the one-hand part on IPN Hand's continuous webcam recordings (people at their own PCs): how
often ONE hand is open + raised + still for ENGAGE_S during the non-gesture parts (D0X: typing,
scratching, resting, reaching). Both hands doing it at the same moment can only be rarer, so this is
an upper bound per minute. Each "would arm" counts once until the hand stops qualifying.

  python -m canvas_app.evaluation.grab_false_starts [--rule]
Output: results/grab/false_starts.json

--two-hands (18 Dec, Varun chose "two-hand grab check"): re-tracks the IPN videos keeping BOTH hands
(cached in data/ipn/_tracks2) and replays the real TwoHandGrab frame by frame, so the number is the
actual accidental-grab rate, not an upper bound.
  python -m canvas_app.evaluation.grab_false_starts --two-hands [--workers 12]
Output: results/grab/false_starts_two_hands.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from types import SimpleNamespace
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from canvas_app.perception import grab as G

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IPN = PROJECT_ROOT / "data" / "ipn"
RESULTS = PROJECT_ROOT / "results" / "grab" / "false_starts.json"


def arm_events(lm: np.ndarray, ts: np.ndarray, aspect: float, use_model: bool) -> int:
    """How many times one hand is open + raised + still for ENGAGE_S (counted once per stretch)."""
    events, start, anchor, fired = 0, None, None, False
    scale = np.array([aspect, 1.0])
    for fr, t in zip(lm, ts):
        ok = (not np.isnan(fr).any()) and fr[0, 1] <= G.MAX_WRIST_Y and G.is_open_hand(fr, aspect, use_model)
        if not ok:
            start, anchor, fired = None, None, False
            continue
        c = G.palm_centre(fr) * scale
        if start is None or float(np.max(np.abs(c - anchor))) > G.STILL_MAX:
            start, anchor, fired = t, c, False
        if not fired and t - start >= G.ENGAGE_S:
            events, fired = events + 1, True
    return events


# ------------------------------------------------------------------ both hands
def track_two(path: Path, model: Optional[Path] = None):
    """Every frame's hands (up to 2): (T, 2, 21, 3) landmarks (NaN = no hand), MediaPipe's handedness
    labels, timestamps, aspect. Same detector settings as the importer."""
    import cv2
    import mediapipe as mpipe
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path.name}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fps = fps if 5.0 <= fps <= 240.0 else 30.0
    model = model or PROJECT_ROOT / "models" / "hand_landmarker.task"
    opts = mpipe.tasks.vision.HandLandmarkerOptions(
        base_options=mpipe.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mpipe.tasks.vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)
    lms, labs, ts = [], [], []
    aspect, i = 4 / 3, 0
    with mpipe.tasks.vision.HandLandmarker.create_from_options(opts) as det:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            aspect = w / h
            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            t = i / fps
            res = det.detect_for_video(mpipe.Image(image_format=mpipe.ImageFormat.SRGB, data=rgb), int(t * 1000) + 1)
            two = np.full((2, 21, 3), np.nan, np.float32)
            lab = ["", ""]
            for k, hand in enumerate((res.hand_landmarks or [])[:2]):
                two[k] = np.array([[p.x, p.y, p.z] for p in hand], np.float32)
                lab[k] = res.handedness[k][0].category_name.lower() if res.handedness else str(k)
            lms.append(two)
            labs.append(lab)
            ts.append(t)
            i += 1
    cap.release()
    return np.stack(lms), np.array(labs), np.asarray(ts), float(aspect)


def _track_job(job):
    name, path, out = job
    try:
        lm, labs, ts, aspect = track_two(Path(path))
        np.savez_compressed(out, lm=lm, labels=labs, ts=ts, aspect=aspect)
        return name, None
    except Exception as exc:  # noqa: BLE001 - one bad video must not stop the rest
        return name, str(exc)


def replay_two(lm: np.ndarray, labs: np.ndarray, ts: np.ndarray, aspect: float) -> Dict[str, float]:
    """Feed the frames through the real TwoHandGrab: grabs started, seconds held, frames with 2 hands."""
    g = G.TwoHandGrab()
    starts, held, two = 0, 0.0, 0
    prev_t = None
    for k in range(len(ts)):
        hands = [SimpleNamespace(landmarks=lm[k, j], handedness=str(labs[k, j]))
                 for j in range(2) if not np.isnan(lm[k, j, 0, 0])]
        two += len(hands) == 2
        for ev in g.update(hands, float(ts[k]), aspect):
            starts += ev["kind"] == "start"
        if g.state.active and prev_t is not None:
            held += float(ts[k]) - prev_t
        prev_t = float(ts[k])
    return {"starts": starts, "held_s": held, "two_hand_frames": two, "frames": len(ts)}


def main_two(workers: int) -> None:
    from canvas_app.learning.ipn_import import find_videos, frame_index, read_annotations
    ann = next((p.parent for p in IPN.rglob("Annot_List.txt")), None)
    if ann is None:
        raise SystemExit("IPN Hand annotations not found under data/ipn")
    segs, _ = read_annotations(ann)
    videos = find_videos(IPN, list(segs))
    cache = IPN / "_tracks2"
    cache.mkdir(parents=True, exist_ok=True)
    todo = [(n, str(p), str(cache / f"{n}.npz")) for n, p in sorted(videos.items()) if not (cache / f"{n}.npz").is_file()]
    print(f"{len(videos)} IPN videos, {len(todo)} to track with both hands ({workers} workers)", flush=True)
    t0 = time.time()
    if todo:
        with mp.get_context("spawn").Pool(max(1, workers)) as pool:
            for i, (name, err) in enumerate(pool.imap_unordered(_track_job, todo), 1):
                if err:
                    print(f"  {name}: {err}", flush=True)
                if i % 10 == 0 or i == len(todo):
                    print(f"  tracked {i}/{len(todo)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    per: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for f in sorted(cache.glob("*.npz")):
        if f.stem not in segs:
            continue
        z = np.load(f)
        lm, labs, ts, aspect = z["lm"].astype(np.float64), z["labels"], z["ts"], float(z["aspect"])
        for lab, s, e in segs[f.stem]:
            a, b = frame_index(ts, 30.0, s), frame_index(ts, 30.0, e) + 1
            if b - a < 5:
                continue
            r = replay_two(lm[a:b], labs[a:b], ts[a:b], aspect)
            d = per[lab]
            for k, v in r.items():
                d[k] += v
            d["minutes"] += float(ts[b - 1] - ts[a]) / 60.0
            d["segments"] += 1
        per["_whole_videos"]["videos"] += 1
    out = {"detector": "trained (HaGRIDv2)" if G.open_model() is not None else "rule",
           "settings": {"engage_s": G.ENGAGE_S, "still_max": G.STILL_MAX, "max_wrist_y": G.MAX_WRIST_Y,
                        "min_apart": G.MIN_APART, "max_level_diff": G.MAX_LEVEL_DIFF},
           "per_label": {k: {"grabs_per_min": round(v["starts"] / max(v["minutes"], 1e-9), 3),
                             "grabs": int(v["starts"]), "held_s": round(v["held_s"], 1),
                             "minutes": round(v["minutes"], 1),
                             "two_hands_share": round(v["two_hand_frames"] / max(v["frames"], 1), 3)}
                         for k, v in sorted(per.items()) if k != "_whole_videos"}}
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.with_name("false_starts_two_hands.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    d = out["per_label"].get("D0X", {})
    print(f"two hands, {out['detector']}: non-gesture (D0X) {d.get('minutes')} min, both hands in view "
          f"{d.get('two_hands_share')}, accidental grabs {d.get('grabs')} = {d.get('grabs_per_min')}/min")
    for k, v in out["per_label"].items():
        print(f"  {k}: {v['grabs']} grabs over {v['minutes']} min (2 hands {v['two_hands_share']:.2f})")


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rule", action="store_true", help="the finger rule instead of the trained detector")
    ap.add_argument("--two-hands", action="store_true", help="re-track both hands and replay the real grab")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args(argv)
    if args.two_hands:
        main_two(args.workers)
        return
    from canvas_app.learning.ipn_import import frame_index, read_annotations
    ann = next((p.parent for p in IPN.rglob("Annot_List.txt")), None)
    if ann is None:
        raise SystemExit("IPN Hand annotations not found under data/ipn")
    segs, _ = read_annotations(ann)
    per_label: Dict[str, Dict[str, float]] = defaultdict(lambda: {"events": 0.0, "minutes": 0.0, "segments": 0.0})
    videos = 0
    for f in sorted((IPN / "_tracks").glob("*.npz")):
        name = f.stem
        if name not in segs:
            continue
        z = np.load(f)
        lm, ts, aspect = z["lm"].astype(np.float64), z["ts"], float(z["aspect"])
        videos += 1
        for lab, s, e in segs[name]:
            a, b = frame_index(ts, 30.0, s), frame_index(ts, 30.0, e) + 1
            if b - a < 5:
                continue
            r = per_label[lab]
            r["events"] += arm_events(lm[a:b], ts[a:b], aspect, not args.rule)
            r["minutes"] += float(ts[b - 1] - ts[a]) / 60.0
            r["segments"] += 1
    out = {"detector": "rule" if args.rule or G.open_model() is None else "trained (HaGRIDv2)",
           "videos": videos, "engage_s": G.ENGAGE_S, "still_max": G.STILL_MAX, "max_wrist_y": G.MAX_WRIST_Y,
           "per_label": {k: {"one_hand_arms_per_min": round(v["events"] / max(v["minutes"], 1e-9), 3),
                             "events": int(v["events"]), "minutes": round(v["minutes"], 1),
                             "segments": int(v["segments"])} for k, v in sorted(per_label.items())}}
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    name = RESULTS.with_name("false_starts_rule.json") if args.rule else RESULTS
    name.write_text(json.dumps(out, indent=2), encoding="utf-8")
    d = out["per_label"].get("D0X", {})
    print(f"{out['detector']}: {videos} videos; non-gesture (D0X) {d.get('minutes')} min, "
          f"one hand would arm {d.get('one_hand_arms_per_min')} times/min (upper bound for two hands)")
    for k, v in out["per_label"].items():
        print(f"  {k}: {v['one_hand_arms_per_min']:.3f}/min over {v['minutes']} min")


if __name__ == "__main__":
    main()
