"""How often would the two-hand grab start by accident? (17 Dec)

The grab needs BOTH hands open, raised and still for ENGAGE_S. Public recordings of strangers with
both hands tracked don't exist here (IPN Hand's tracks and all our clips follow one hand), so this
measures the one-hand part on IPN Hand's continuous webcam recordings (people at their own PCs): how
often ONE hand is open + raised + still for ENGAGE_S during the non-gesture parts (D0X: typing,
scratching, resting, reaching). Both hands doing it at the same moment can only be rarer, so this is
an upper bound per minute. Each "would arm" counts once until the hand stops qualifying.

  python -m canvas_app.evaluation.grab_false_starts [--rule]
Output: results/grab/false_starts.json
"""
from __future__ import annotations

import argparse
import json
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


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rule", action="store_true", help="the finger rule instead of the trained detector")
    args = ap.parse_args(argv)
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
