"""Import gesture clips recorded with Pavan's collector (his repo: canvas_app/collect_dataset.py).

His format: data/gesture_dataset/<participant>/<session>/<clip_id>_<label>.npz with
  landmarks (32, 21, 3) normalised image coords (zeros where the hand was lost),
  hand_present (32,) 0/1, timestamps (32,) s, metadata_json (participant_id, label, context,
  camera_resolution, hand, ...).
Ours (learning/dataset.py): landmarks (T, 21, 3) with NaN where the hand was lost, timestamps,
handedness "Left"/"Right", label, user, aspect (w/h), under data/clips/<user>/<label>/.

Both collectors use the same mirrored camera class and the same frozen class names
(common/vocabulary.py), so labels and directions carry over unchanged (never mirrored).
Participant ids are mapped to PEOPLE: his P01 and P02 were recorded by the same person (his
train_gesture.py: PARTICIPANT_GROUPS), so both become one user ("pv_person1"); otherwise the
leave-one-person-out test would train on someone and then "test on a stranger" who is the same person.

    python -m canvas_app.learning.import_pavan --src D:\\gesture_dataset [--dry-run]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from canvas_app.learning.dataset import CLASS_TO_INDEX, DEFAULT_ASPECT, save_clip

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAX_MISSING = 0.5            # same rule as the trainer: more than half the frames without a hand is unusable
# his participant ids -> actual people (from his train_gesture.py, 11 Dec)
PERSON_OF = {"P01": "person1", "P02": "person1", "P03": "person2"}


def _metadata(z) -> Dict[str, object]:
    try:
        return json.loads(str(z["metadata_json"]))
    except Exception:  # noqa: BLE001 - older clips may have none
        return {}


def _aspect(meta: Dict[str, object]) -> float:
    res = meta.get("camera_resolution")
    try:
        w, h = float(res[0]), float(res[1])          # type: ignore[index]
        if w > 0 and h > 0:
            return w / h
    except Exception:  # noqa: BLE001
        pass
    return DEFAULT_ASPECT


def convert(path: Path, prefix: str, person_of: Optional[Dict[str, str]] = None) -> Tuple[Optional[dict], str]:
    """One clip of his -> the arguments for our save_clip, or (None, reason)."""
    try:
        z = np.load(path, allow_pickle=False)
    except Exception as exc:  # noqa: BLE001
        return None, f"unreadable ({exc})"
    meta = _metadata(z)
    label = str(meta.get("label") or "")
    if label not in CLASS_TO_INDEX:           # no metadata: the file name ends with "_<label>"
        label = next((c for c in sorted(CLASS_TO_INDEX, key=len, reverse=True)
                      if path.stem.endswith("_" + c)), label)
    if label not in CLASS_TO_INDEX:
        return None, f"unknown label {label!r}"
    if "landmarks" not in z.files or "timestamps" not in z.files:
        return None, "no landmarks/timestamps"
    lm = np.asarray(z["landmarks"], np.float32).copy()
    if lm.ndim != 3 or lm.shape[1:] != (21, 3):
        return None, f"landmarks shape {lm.shape}"
    present = np.asarray(z["hand_present"], bool) if "hand_present" in z.files \
        else np.abs(lm).reshape(len(lm), -1).sum(1) > 0
    if 1.0 - present.mean() > MAX_MISSING:
        return None, f"hand missing in {100 * (1 - present.mean()):.0f}% of frames"
    lm[~present] = np.nan
    participant = str(meta.get("participant_id") or path.parent.parent.name)
    hand = str(meta.get("hand") or "right").lower()
    return {
        "landmarks": lm, "timestamps": np.asarray(z["timestamps"], np.float64),
        "handedness": "Left" if hand.startswith("l") else "Right", "label": label,
        "user": f"{prefix}{(PERSON_OF if person_of is None else person_of).get(participant, participant)}",
        "aspect": _aspect(meta), "participant": participant,
        "context": str(meta.get("context", "gesture")),
        "clip_id": f"{participant}_{meta.get('session_id') or path.parent.name}_{meta.get('clip_id') or path.stem}",
    }, ""


def run(src: Path, dest: Path, prefix: str = "pv_", dry_run: bool = False,
        person_of: Optional[Dict[str, str]] = None) -> Dict[str, object]:
    counts: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    skipped: collections.Counter = collections.Counter()
    examples: Dict[str, str] = {}
    written = existing = 0
    for f in sorted(Path(src).rglob("*.npz")):
        c, why = convert(f, prefix, person_of)
        if c is None:
            skipped[why.split(" (")[0]] += 1
            examples.setdefault(why, str(f))
            continue
        out = dest / c["user"] / c["label"] / f"{c['clip_id']}.npz"
        counts[c["user"]][c["label"]] += 1
        if out.exists():
            existing += 1
            continue
        if not dry_run:
            save_clip(out, c["landmarks"], c["timestamps"], c["handedness"], c["label"], c["user"], c["aspect"])
        written += 1
    return {"participants": {u: dict(sorted(v.items())) for u, v in sorted(counts.items())},
            "written": written, "already_there": existing, "skipped": dict(skipped), "examples": examples}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="his data/gesture_dataset folder")
    ap.add_argument("--dest", default=str(PROJECT_ROOT / "data" / "clips"))
    ap.add_argument("--prefix", default="pv_")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--people", default="",
                    help='override who is who, e.g. "P01=person1,P02=person1,P03=person2,P04=person3"')
    a = ap.parse_args(argv)
    person_of = None
    if a.people:
        person_of = dict(kv.split("=", 1) for kv in a.people.split(",") if "=" in kv)
    src = Path(a.src)
    if not src.is_dir():
        print(f"Folder not found: {src}")
        return 2
    r = run(src, Path(a.dest), a.prefix, a.dry_run, person_of)
    print(("DRY RUN, nothing written. " if a.dry_run else "")
          + f"{r['written']} clips imported, {r['already_there']} already there.")
    for user, per in r["participants"].items():          # type: ignore[union-attr]
        total = sum(per.values())
        print(f"  {user}: {total} clips  " + ", ".join(f"{k} {v}" for k, v in per.items()))
    if r["skipped"]:
        print("Skipped: " + ", ".join(f"{k}: {v}" for k, v in r["skipped"].items()))  # type: ignore[union-attr]
    return 0


if __name__ == "__main__":
    sys.exit(main())
