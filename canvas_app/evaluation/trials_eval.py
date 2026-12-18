"""Conflict-trial results + baselines, for the report.

    .venv\\Scripts\\python -m canvas_app.evaluation.trials_eval            # all trials in data/app.db
    .venv\\Scripts\\python -m canvas_app.evaluation.trials_eval --participant P01

Every trial logged the evidence each input gave (voice/gesture/gaze: command and part
probabilities + quality). So the SAME trials are re-decided offline by:
  proposed            the system as it ran (logged decision)
  fixed_weights       same equation, w_k fixed (0.5/0.3/0.2), no quality scaling
  no_conflict_check   same equation without the "inputs disagree" rule
  equation_resolves_safe  the demo's policy (19 Dec): a conflict on a SAFE command is settled by the
                      equation, only risky commands ask
  no_friction         same equation with lambda = 0 (no crowding penalty)
  speech_over_gesture the usual rule: the voice command wins; the part is the one named,
                      else the one pointed at, else the one looked at; never asks back
Scored with the trial runner's own rule (trials/runner.py: score_outcome): correct / wrong /
clarified / missed. 'wrong' (a confident wrong action) is the error that matters most.

Output: results/trials/{trials_eval.json, outcomes.csv, by_condition.csv} and figures
results/trials/{outcome_by_method.png, accuracy_by_spacing.png}.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from canvas_app.fusion.engine import EngineConfig, ScoringEngine
from canvas_app.fusion.types import ModalityEvidence, Target
from canvas_app.trials.runner import TrialConfig, Trial, grid_targets, score_outcome

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT = PROJECT_ROOT / "results" / "trials"
METHODS = ["proposed", "fixed_weights", "no_conflict_check", "equation_resolves_safe", "no_friction",
           "speech_over_gesture"]
OUTCOMES = ["correct", "clarified", "wrong", "missed"]


# ------------------------------------------------------------------ loading
def load_trials(participant: Optional[str] = None, db_path: Optional[Path] = None,
                trial_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Trial records from the database, else from data/trials/*/trials.jsonl."""
    rows: List[Dict[str, Any]] = []
    from canvas_app.core.db import DB_PATH, open_db
    db = open_db(db_path or DB_PATH) if (db_path or DB_PATH).is_file() else None
    if db is not None:
        q = "SELECT participant, run, payload FROM trials" + (" WHERE participant = ?" if participant else "")
        for r in db.query(q + " ORDER BY run, idx", (participant,) if participant else ()):
            rec = json.loads(r["payload"])
            rec["participant"], rec["run"] = r["participant"], r["run"]
            rows.append(rec)
    if not rows:
        for f in sorted(Path(trial_dir or PROJECT_ROOT / "data" / "trials").glob("*/trials.jsonl")):
            who = f.parent.name.rsplit("_", 2)[0]
            if participant and who != participant:
                continue
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    rec["participant"], rec["run"] = who, f.parent.name
                    rows.append(rec)
    return rows


def _trial(rec: Dict[str, Any]) -> Trial:
    return Trial(rec["index"], rec["condition"], rec["spacing"], rec["noise"], rec["goal"], rec.get("said"),
                 rec["expected"], rec.get("instruction", ""))


def _targets(rec: Dict[str, Any]) -> List[Target]:
    if rec.get("targets"):
        return [Target(t["id"], t["id"], t["x"], t["y"], t["r"], group="trial") for t in rec["targets"]]
    cfg = TrialConfig()
    return grid_targets(cfg.n_targets, rec["spacing"], cfg.target_r)       # same deterministic grid


def _evidence(info: Dict[str, Any]) -> Dict[str, ModalityEvidence]:
    """Logged evidence back into engine inputs. `dt` = input time minus t_ref (logged since the
    time-weighted equation), so re-deciding with t_ref = 0 reproduces the time factor; older logs
    have no dt and get no time weighting."""
    out = {}
    for k, e in (info.get("evidence") or {}).items():
        out[k] = ModalityEvidence(k, e.get("cmd"), e.get("tgt"), float(e.get("quality", 0.0)),
                                  bool(e.get("cmd") or e.get("tgt")), t=e.get("dt"))
    return out


# ------------------------------------------------------------------ re-deciding
def fixed_weights(evidence: Dict[str, ModalityEvidence], base: Dict[str, float]) -> Dict[str, float]:
    """Base weights renormalised over the inputs that are present; quality ignored."""
    present = {k: base.get(k, 0.0) for k, ev in evidence.items() if ev.present}
    total = sum(present.values()) or 1.0
    return {k: present.get(k, 0.0) / total for k in ("voice", "gesture", "gaze")}


def _engine(method: str) -> ScoringEngine:
    from canvas_app.maintenance.scenario import COMMANDS
    cfg = EngineConfig()
    if method == "no_conflict_check":
        cfg.conflict_check = False
    if method == "equation_resolves_safe":
        from canvas_app.fusion.engine import DEMO_CONFLICT_ASK_TIERS
        cfg.conflict_ask_tiers = DEMO_CONFLICT_ASK_TIERS
    if method == "no_friction":
        cfg.lam = 0.0
        cfg.tiers = {name: {**t, "lam": 0.0} for name, t in cfg.tiers.items()}
    return ScoringEngine(COMMANDS, cfg, weight_fn=fixed_weights if method == "fixed_weights" else None)


def speech_over_gesture(ev: Dict[str, ModalityEvidence]):
    """(kind, command, target) by the fixed rule."""
    def top(d):
        return max(d, key=d.get) if d else None
    v, g, z = ev.get("voice"), ev.get("gesture"), ev.get("gaze")
    cmd = top(v.command_probs) if v and v.command_probs else (top(g.command_probs) if g and g.command_probs else None)
    if cmd is None:
        return "ignore", None, None
    tgt = (top(v.target_probs) if v and v.target_probs else None) or \
          (top(g.target_probs) if g and g.target_probs else None) or (top(z.target_probs) if z and z.target_probs else None)
    if tgt is None:
        return "clarify", cmd, None              # "which part?"
    return "execute", cmd, tgt


def redecide(rec: Dict[str, Any], method: str, engines: Dict[str, ScoringEngine]) -> str:
    tr = _trial(rec)
    res = rec.get("result")
    if method == "proposed" or not res:
        return rec["outcome"]                    # no decision at all (timeout): same for every method
    info, logged = res.get("info") or {}, res.get("decision") or {}
    ev = _evidence(info)
    if method == "speech_over_gesture":
        kind, cmd, tgt = speech_over_gesture(ev)
        return score_outcome(tr, kind, tgt, cmd)
    gates = logged.get("gates") or {}
    dec = engines[method].decide(ev, _targets(rec), gates.get("G_toggle", 1.0), gates.get("I_intent", 1.0), True,
                                 t_ref=0.0)
    best = dec.best.candidate if dec.best else None
    return score_outcome(tr, dec.kind, best.target if best else None, best.command if best else None)


# ------------------------------------------------------------------ report
def evaluate(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    engines = {m: _engine(m) for m in METHODS + ["replay"] if m not in ("proposed", "speech_over_gesture")}
    table = []
    for rec in rows:
        row = {k: rec.get(k) for k in ("participant", "run", "index", "condition", "spacing", "noise",
                                       "latency_s", "snr_db")}
        for m in METHODS:
            row[m] = redecide(rec, m, engines)
        row["replay"] = redecide(rec, "replay", engines)    # proposed, re-decided offline
        table.append(row)

    def rates(sub, m):
        n = len(sub)
        return {o: (sum(r[m] == o for r in sub) / n if n else float("nan")) for o in OUTCOMES} | {"n": n}

    out: Dict[str, Any] = {"n_trials": len(table), "participants": sorted({r["participant"] for r in table}),
                           "overall": {m: rates(table, m) for m in METHODS},
                           # sanity check: offline re-decision of the proposed system vs what it did live.
                           # Below ~95% means the logged evidence is not enough to trust the baselines.
                           "replay_agreement": (sum(r["replay"] == r["proposed"] for r in table) / len(table))
                           if table else None}
    for key in ("condition", "spacing", "noise"):
        out[f"by_{key}"] = {str(v): {m: rates([r for r in table if r[key] == v], m) for m in METHODS}
                            for v in sorted({r[key] for r in table}, key=str)}
    lat = [r["latency_s"] for r in table if r["latency_s"] is not None]
    out["latency_s"] = {"median": float(np.median(lat)), "p90": float(np.percentile(lat, 90))} if lat else None
    snr = defaultdict(list)
    for r in table:
        if r["snr_db"] is not None:
            snr[r["noise"]].append(r["snr_db"])
    out["snr_db_median"] = {k: float(np.median(v)) for k, v in snr.items()}
    conflict = [r for r in table if r["condition"] == "conflict"]
    if conflict:     # the key safety claim: on a contradiction, ask instead of silently guessing
        out["conflict"] = {m: {"asked": rates(conflict, m)["correct"], "silently_wrong": rates(conflict, m)["wrong"]}
                           for m in METHODS}
    out["table"] = table
    return out


def write_outputs(res: Dict[str, Any], out_dir: Path = OUT) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "trials_eval.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    if res["table"]:
        with (out_dir / "outcomes.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(res["table"][0]))
            w.writeheader()
            w.writerows(res["table"])
    with (out_dir / "by_condition.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["condition", "method", "n"] + OUTCOMES)
        for cond, by_m in res.get("by_condition", {}).items():
            for m, r in by_m.items():
                w.writerow([cond, m, r["n"]] + [round(r[o], 4) for o in OUTCOMES])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        colours = {"correct": "#3a9d5d", "clarified": "#e0b341", "wrong": "#d0453a", "missed": "#9aa3ad"}
        fig, ax = plt.subplots(figsize=(8, 3.6))
        left = np.zeros(len(METHODS))
        for o in OUTCOMES:
            vals = np.array([res["overall"][m][o] for m in METHODS])
            ax.barh(METHODS, vals, left=left, color=colours[o], label=o)
            left += vals
        ax.set_xlim(0, 1)
        ax.set_xlabel("share of trials")
        ax.invert_yaxis()
        ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / "outcome_by_method.png", dpi=160)
        plt.close(fig)
        sp = res.get("by_spacing", {})
        if sp:
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            xs = sorted(sp, key=float)
            for m in METHODS:
                ax.plot([float(x) for x in xs], [sp[x][m]["correct"] for x in xs], marker="o", label=m)
            ax.set_xlabel("target spacing (fraction of screen)")
            ax.set_ylabel("correct")
            ax.set_ylim(0, 1)
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(out_dir / "accuracy_by_spacing.png", dpi=160)
            plt.close(fig)
    except Exception as exc:  # noqa: BLE001 - figures are optional
        print(f"(figures skipped: {exc})")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--participant")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    rows = load_trials(a.participant)
    if not rows:
        print("No trials yet: run the conflict trials first (test mode, POST /api/trials/start).")
        return 1
    res = evaluate(rows)
    write_outputs(res, a.out)
    print(f"{res['n_trials']} trials from {', '.join(res['participants'])}")
    print(f"{'method':<22}" + "".join(f"{o:>11}" for o in OUTCOMES))
    for m in METHODS:
        print(f"{m:<22}" + "".join(f"{res['overall'][m][o]:>11.1%}" for o in OUTCOMES))
    if "conflict" in res:
        print("\nconflicting inputs: " + ", ".join(f"{m}: asked {v['asked']:.0%} / silently wrong "
                                                 f"{v['silently_wrong']:.0%}" for m, v in res["conflict"].items()))
    print(f"\noffline replay agrees with the live decision on {res['replay_agreement']:.1%} of trials"
          " (baselines are only trustworthy if this is high)")
    print(f"Written to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
