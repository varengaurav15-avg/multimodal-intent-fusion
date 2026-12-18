"""False activations per minute: how often the system acts when the user did NOT mean it.

Protocol: start the server, switch the system ON (wave or the toggle), then let a participant do
ordinary things for N minutes (talk with their hands, reach, scratch, type, chat) without giving
any command. Everything is logged. Then:

    .venv\\Scripts\\python -m canvas_app.evaluation.false_activations                # latest session
    .venv\\Scripts\\python -m canvas_app.evaluation.false_activations --session <id> --minutes 5

Every decision in that session is re-decided offline with the logged evidence and intent features:
  as_logged     what the system really did
  no_gate       I_intent always 1 (Stage 1 switched off)
  rule_gate     the hand-written intent rules only
  learned_gate  the trained intent gate (models/intent/intent_gate.onnx), if it exists
An "activation" is a decision that would execute or ask to confirm. In this protocol every
activation is a false one. Output: results/false_activations/<session>.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from canvas_app.fusion.engine import EngineConfig, ScoringEngine
from canvas_app.fusion.types import Target
from canvas_app.evaluation.trials_eval import _evidence
from canvas_app.gating.gates import IntentGate

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT = PROJECT_ROOT / "results" / "false_activations"
ACTIVATE = ("execute", "confirm")


def load_session(session: Optional[str] = None, db_path: Optional[Path] = None):
    """(session id, [(t, decision payload)], duration_s) from the database."""
    from canvas_app.core.db import DB_PATH, open_db
    db = open_db(db_path or DB_PATH)
    if db is None:
        raise SystemExit("database not available")
    if session is None:
        rows = db.query("SELECT id FROM sessions ORDER BY started DESC, rowid DESC LIMIT 1")
        if not rows:
            raise SystemExit("no sessions logged yet")
        session = rows[0]["id"]
    span = db.query("SELECT MIN(t) AS a, MAX(t) AS b FROM events WHERE session_id = ?", (session,))
    a, b = (span[0]["a"], span[0]["b"]) if span else (None, None)
    decs = [(r["t"], json.loads(r["payload"])) for r in
            db.query("SELECT t, payload FROM events WHERE session_id = ? AND type = 'decision' ORDER BY t", (session,))]
    return session, decs, (b - a) if (a is not None and b is not None) else 0.0


def _targets_from(ev) -> List[Target]:
    """Part positions are not logged for demo decisions; spread the named ones far apart
    (friction 0). Only whether the engine fires matters here, not which part."""
    ids = sorted({t for e in ev.values() for t in (e.target_probs or {})})
    return [Target(t, t, 10.0 * i, 0.0, 0.03) for i, t in enumerate(ids)]


def count(decisions: List[Dict[str, Any]], learned: Optional[IntentGate] = None) -> Dict[str, Dict[str, Any]]:
    from canvas_app.maintenance.scenario import COMMANDS
    engine = ScoringEngine(COMMANDS, EngineConfig())
    rule = IntentGate(model_path=PROJECT_ROOT / "models" / "intent" / "__none__.onnx")   # rules only
    variants = ["as_logged", "no_gate", "rule_gate"] + (["learned_gate"] if learned is not None else [])
    out = {v: {"activations": 0, "examples": []} for v in variants}
    for d in decisions:
        info = d.get("info") or {}
        gates = d.get("gates") or {}
        g = float(gates.get("G_toggle", 1.0))
        feats = (info.get("intent") or {}).get("features") or {}
        ev = _evidence(info)
        tg = _targets_from(ev)
        kinds = {"as_logged": d.get("kind")}
        gate_values = [("no_gate", 1.0), ("rule_gate", rule.rule(feats).value)]
        if learned is not None:
            gate_values.append(("learned_gate", learned(feats).value))
        for v, i in gate_values:
            kinds[v] = engine.decide(ev, tg, g, i, True, t_ref=0.0).kind
        for v, k in kinds.items():
            if k in ACTIVATE:
                out[v]["activations"] += 1
                if len(out[v]["examples"]) < 10:
                    out[v]["examples"].append({"speech": info.get("speech"), "gesture": info.get("gesture"),
                                               "kind": k, "intent": (info.get("intent") or {}).get("reason")})
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", help="session id (default: the latest)")
    ap.add_argument("--minutes", type=float, help="length of the 'no commands' period (default: whole session)")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    session, decs, dur_s = load_session(a.session)
    minutes = a.minutes or dur_s / 60.0
    learned = IntentGate()
    res = count([d for _, d in decs], learned if learned.mode == "learned" else None)
    for v in res.values():
        v["per_minute"] = round(v["activations"] / minutes, 3) if minutes > 0 else None
    report = {"session": session, "minutes": round(minutes, 2), "decisions": len(decs), "variants": res}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{session}.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"session {session}: {len(decs)} decisions in {minutes:.1f} min")
    for v, r in res.items():
        print(f"  {v:<13} {r['activations']:>4} false activations  ({r['per_minute']} per minute)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
