"""Pick the best gesture model + training recipe from the LOPO results, train it, make it active.

    python -m canvas_app.learning.select_best            # print the ranking only
    python -m canvas_app.learning.select_best --final    # + train the winner, write active.json

Ranking = mean live_score over held-out people (live_eval.py: live recall minus twice the wrong
commands and false fires), i.e. how it behaves for a stranger in the real loop, not whole-clip
accuracy. Each recipe is scored at its best confidence floor (train.TAU_FLOORS, chosen on the
held-out people), and the final model uses that floor. Ties go to fewer wrong commands, then to the
faster model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / "results" / "gesture"
MODEL_DIR = PROJECT_ROOT / "models" / "gesture"
SPEED_ORDER = ["cnn", "transformer", "gru", "stgcn"]      # benchmark: fastest first


def ranking(results_dir: Path = RESULTS) -> List[Dict]:
    rows = []
    for f in sorted(Path(results_dir).glob("*_lopo.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        m = r.get("mean", {})
        if "live_score" not in m or "recipe" not in r:
            continue                                   # old result without live scoring
        m = dict(m) | (r.get("at_tau_floor") or {})     # scored at the best confidence floor, if swept
        rows.append({"file": f.name, "model": r["model"], "recipe": r["recipe"],
                     "tau_floor": r.get("tau_floor", 0.0),
                     "live_score": m["live_score"], "live_recall": m.get("live_recall"),
                     "live_wrong": m.get("live_wrong", 0.0), "live_false_fire": m.get("live_false_fire"),
                     "personal_live_recall": m.get("personal_live_recall"), "accuracy": m.get("accuracy")})
    speed = {n: i for i, n in enumerate(SPEED_ORDER)}
    rows.sort(key=lambda x: (-round(x["live_score"], 3), x["live_wrong"] or 0.0, speed.get(x["model"], 9)))
    return rows


def final_args(best: Dict) -> List[str]:
    rec = best["recipe"]
    args = ["--model", best["model"], "--final", "--epochs", str(rec.get("epochs", 60))]
    if rec.get("init"):
        args += ["--init", rec["init"]]
    if rec.get("extra"):
        extra = rec["extra"] if isinstance(rec["extra"], list) else [rec["extra"]]
        args += ["--extra", *extra, "--extra-cap", str(rec.get("extra_cap", 1500))]
    if not rec.get("crops", True):
        args.append("--no-crops")
    if rec.get("aug_basic"):
        args.append("--aug-basic")
    if best.get("tau_floor"):
        args += ["--tau-floor", f"{best['tau_floor']:.2f}"]
    return args


def _fmt(v: Optional[float]) -> str:
    return "-" if v is None or v != v else f"{v:.3f}"


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--out", type=Path, default=MODEL_DIR)
    p.add_argument("--final", action="store_true", help="train the winner and write active.json")
    a = p.parse_args(argv)
    rows = ranking(a.results)
    if not rows:
        print("No LOPO results with live scores yet: run tools\\train_all.bat first.")
        return 1
    print(f"{'rank':<5}{'model + recipe':<28}{'floor':>6}{'live score':>11}{'live rec.':>11}{'live wrong':>11}"
          f"{'false fire':>11}{'setup rec.':>11}")
    for i, r in enumerate(rows, 1):
        print(f"{i:<5}{r['model'] + r['recipe'].get('tag', ''):<28}{r['tau_floor']:>6.2f}{_fmt(r['live_score']):>11}"
              f"{_fmt(r['live_recall']):>11}{_fmt(r['live_wrong']):>11}{_fmt(r['live_false_fire']):>11}"
              f"{_fmt(r['personal_live_recall']):>11}")
    best = rows[0]
    a.results.mkdir(parents=True, exist_ok=True)
    (a.results / "best.json").write_text(json.dumps({"best": best, "ranking": rows}, indent=2), encoding="utf-8")
    print(f"\nBest: {best['model']}{best['recipe'].get('tag', '')}  (live score {best['live_score']:.3f})")
    if a.final:
        from canvas_app.learning import train
        args = final_args(best) + ["--out", str(a.out)]
        print("Training the final model: train " + " ".join(args))
        train.main(args)
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "active.json").write_text(json.dumps({"name": best["model"], "recipe": best["recipe"]},
                                                      indent=2), encoding="utf-8")
        print(f"Active gesture model: {best['model']}  ({a.out / 'active.json'})")
    return 0


if __name__ == "__main__":
    code = main()
    from canvas_app.common.process import exit_after_gpu_run
    exit_after_gpu_run(code)
