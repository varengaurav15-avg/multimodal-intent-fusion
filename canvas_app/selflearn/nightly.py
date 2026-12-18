"""Nightly self-learning run (17 Dec): retrain on what the day collected, keep it only if it is better.

    python -m canvas_app.selflearn.nightly [--force] [--seeds 6] [--dry-run]
    (tools\\nightly_learn.bat runs it; tools\\install_nightly.bat schedules that for 3 am every day)

1. Skips everything while the app is running (port 8765 answers): training next to a live demo would
   slow it down.
2. Gestures: when at least MIN_NEW_CLIPS new clips were collected from use (data/clips/auto_*), trains the
   live recipe (6 cnn seeds averaged, the 17 Dec batch-4 data + every recorded person incl. the new clips)
   into models/candidates/nightly_<date>_ens, scores it on the stranger test (thresholds chosen on the cal
   half, numbers from the report half), and puts it live only if recall, precision and ignored are each
   at least the live model's (0.5 point slack) and their sum is higher. The old model is kept in
   models/gesture_backup_nightly_<date> (last 3 kept), then the intent gate is retrained on the new model.
3. Trust weights: learning/train_weights.py --live on the trials plus the day's outcomes
   (data/learned/outcomes.jsonl); it saves only when better on held-out people.
Everything is written to data/learned/nightly.json (history) and printed (the .bat keeps the log).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATE = PROJECT_ROOT / "data" / "learned" / "nightly.json"
MIN_NEW_CLIPS = 40
SLACK = 0.005
KEEP_BACKUPS = 3
# the live recipe (tools/train_stranger4.sh, 17 Dec)
EXTRA = ["data\\clips_jester\\train:800", "data\\clips_ipn_big\\train:2000", "data\\clips_jester_more\\train\\wave:400",
         "data\\clips_hagrid\\point:400", "data\\clips_hagrid\\peace:400", "data\\clips_hagrid\\fist:400",
         "data\\clips_hagrid\\none:1500"]


def say(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def app_running(port: int = 8765) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def load_state() -> Dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"history": []}


def save_state(st: Dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1), encoding="utf-8")
    os.replace(tmp, STATE)


def auto_clips() -> List[Path]:
    return sorted((PROJECT_ROOT / "data" / "clips").glob("auto_*/*/*.npz"))


def better(new: Dict, old: Dict) -> bool:
    keys = ("recall", "precision", "ignored")
    if any(float(new[k]) < float(old.get(k, 0.0)) - SLACK for k in keys):
        return False
    return sum(float(new[k]) for k in keys) > sum(float(old.get(k, 0.0)) for k in keys)


def run(cmd: List[str]) -> int:
    say("$ " + " ".join(cmd[2:] if cmd[:1] == [sys.executable] else cmd))
    return subprocess.call(cmd, cwd=str(PROJECT_ROOT))


def live_numbers() -> Dict:
    active = PROJECT_ROOT / "models" / "gesture" / "active.json"
    try:
        nums = json.loads(active.read_text(encoding="utf-8")).get("stranger_report_half")
        if nums:
            return nums
    except (OSError, ValueError):
        pass
    from canvas_app.learning.stranger_eval import fit_strangers
    say("live model has no stored stranger numbers: measuring them")
    return fit_strangers(PROJECT_ROOT / "models" / "gesture")


def train_gestures(day: str, seeds: int) -> Optional[Path]:
    cand = PROJECT_ROOT / "models" / "candidates"
    members = []
    for s in range(seeds):
        if app_running():
            say("the app was started: training stopped so the live system stays fast")
            return None
        out = cand / f"nightly_{day}_s{s}"
        rc = run([sys.executable, "-u", "-m", "canvas_app.learning.train", "--model", "cnn", "--final",
                  "--tau-floor", "0.98", "--init", "models\\pretrained\\{model}_jester.pt", "--extra", *EXTRA,
                  "--seed", str(s), "--out", str(out)])
        if rc == 0 and (out / "cnn.onnx").is_file():
            members.append(str(out))
        else:
            say(f"seed {s} failed (exit {rc})")
    if len(members) < max(2, seeds // 2):
        return None
    ens = cand / f"nightly_{day}_ens"
    rc = run([sys.executable, "-u", "-m", "canvas_app.learning.ensemble", *members, "--out", str(ens)])
    return ens if rc == 0 and (ens / "ensemble.onnx").is_file() else None


def promote(ens: Path, fit: Dict, day: str) -> None:
    from canvas_app.learning.stranger_eval import apply_thresholds
    live = PROJECT_ROOT / "models" / "gesture"
    backup = PROJECT_ROOT / "models" / f"gesture_backup_nightly_{day}"
    if not backup.exists():
        shutil.copytree(live, backup)
    old = sorted((PROJECT_ROOT / "models").glob("gesture_backup_nightly_*"))
    for d in old[:-KEEP_BACKUPS]:
        shutil.rmtree(d, ignore_errors=True)
    for f in ("ensemble.onnx", "ensemble.json"):
        shutil.copy2(ens / f, live / f)
    apply_thresholds(live, fit["tau"], fit["tau_class"], fit["confirm"])
    (live / "active.json").write_text(json.dumps({
        "name": "ensemble", "source": f"{ens.relative_to(PROJECT_ROOT).as_posix()} (nightly self-learning, {day})",
        "stranger_report_half": {k: fit[k] for k in ("recall", "precision", "ignored")},
        "chosen_on": "cal half of IPN test + Jester val people; fist wrist rule 0.84"}, indent=2), encoding="utf-8")
    say(f"new gesture model live; old one in {backup.name}")
    run([sys.executable, "-u", "-m", "canvas_app.learning.train_intent", "--model", "active"])


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Nightly self-learning: retrain, keep only if better")
    ap.add_argument("--force", action="store_true", help="train even with few new clips")
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true", help="only say what would be done")
    args = ap.parse_args(argv)
    os.chdir(PROJECT_ROOT)
    day = time.strftime("%Y%m%d")
    st = load_state()
    rec: Dict = {"day": day, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    if app_running():
        say("the app is running: nothing trained tonight (it would slow the live system down)")
        rec["skipped"] = "app running"
        st["history"] = (st.get("history") or [])[-60:] + [rec]
        save_state(st)
        return 0
    clips = auto_clips()
    new = len(clips) - int(st.get("clips_at_last_train", 0))
    say(f"clips learned from use: {len(clips)} in all, {new} new since the last training")
    rec["clips"], rec["new_clips"] = len(clips), new
    if args.dry_run:
        say("dry run: stopping here")
        return 0
    if new >= MIN_NEW_CLIPS or args.force:
        ens = train_gestures(day, args.seeds)
        if ens is None:
            rec["gestures"] = "training failed"
        else:
            from canvas_app.learning.stranger_eval import fit_strangers
            fit, old = fit_strangers(ens), live_numbers()
            say(f"strangers, report half: new {fit['recall']:.3f} / {fit['precision']:.3f} / {fit['ignored']:.3f}"
                f"  live {old.get('recall', 0):.3f} / {old.get('precision', 0):.3f} / {old.get('ignored', 0):.3f}"
                "  (recall / precision / ignored)")
            rec["gestures"] = {"new": fit, "live": old, "promoted": better(fit, old)}
            if better(fit, old):
                promote(ens, fit, day)
            else:
                say("not better on people it never saw: the live model stays")
            st["clips_at_last_train"] = len(clips)
    else:
        rec["gestures"] = f"not enough new clips (need {MIN_NEW_CLIPS})"
        say(rec["gestures"])
    rc = run([sys.executable, "-u", "-m", "canvas_app.learning.train_weights", "--live"])
    rec["weights_exit"] = rc
    rec["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    st["history"] = (st.get("history") or [])[-60:] + [rec]
    save_state(st)
    say("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
