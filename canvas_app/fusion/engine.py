"""Stage 2: the core scoring engine.

    Score(c,p) = G_toggle * I_intent * [ sum_k w~_k(t) * P_k(c,p)  -  lambda_c * F(p) ]
    P_k(c,p)   = P_k(c) * P_k(p | c)
    u_k        = w_k * r_k * exp(-(t_ref - t_k)^2 / (2 sigma_t^2))     (input k dropped if r_k < 0.05)
    w~_k       = u_k / sum_m u_m          signal gate: sum_k u_k >= tau_signal, else "signal too weak"
    lambda_c, Min_c, Margin_c depend on the command's risk tier (SAFE / HIGH).

Steps for one command episode:
  1. Candidate generation: only actions that at least one input finds plausible
     (commands and targets above a small share of that input's best guess). Without
     this, a scene with 50 parts spreads every probability so thin that no margin is
     ever reached.
  2. Each input's two factors are renormalised over the candidate set; an input with no
     opinion on a factor is uniform over it.
  3. Weights adapt to the situation: base trust x current reliability r_k of that input
     (noise, speech confidence, tracking, face found...) x how close in time its evidence is
     to the moment the user referred to (the word "this", else the gesture). Too little
     signal in total and nothing is decided ("say that again"). A learned weight network
     can replace the normalised weights (learned_weights.py); the signal gate stays.
  4. Friction F(i) in [0, 1) measures how crowded target i is on screen.
     friction_mode="score"  : subtract lambda_c*F (synopsis formulation)
     friction_mode="margin" : add mu*F to the required margin instead (alternative)
  5. Decision: execute the best candidate only if it leads the runner-up by Margin_c and
     reaches Min_c (of the best candidate's command tier); otherwise clarify or ignore.
     High-risk commands (remove, replace, tighten, complete, reset) need a clearer win.
     Destructive commands go to confirmation; operator-only commands need a verified operator.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from canvas_app.fusion.types import (Candidate, CandidateScore, CommandSpec, Decision,
                                     ModalityEvidence, Target)

DEMO_CONFLICT_ASK_TIERS = ("high", "default")   # demo scene: only risky commands ask on a conflict
MODALITIES = ("voice", "gesture", "gaze")

# Risk tiers: how much friction costs, how good and how clear the winner must be.
SAFE_COMMANDS = ("inspect", "mark", "explode", "assemble", "next_step", "previous_step", "undo")
HIGH_COMMANDS = ("remove", "replace", "tighten", "complete", "reset")


@dataclass
class EngineConfig:
    # 19 Dec (Varun): gaze 0.2 -> 0.1 ("gaze is backfiring: keep it, but don't give it priority"), and voice
    # and gesture equal ("it chooses voice over gesture: prioritise both equally"; was 0.5 / 0.3). Each
    # input's reliability r_k now decides a disagreement; equally sure inputs tie and the system asks.
    base_weights: Dict[str, float] = field(default_factory=lambda: {"voice": 0.45, "gesture": 0.45, "gaze": 0.1})
    # Defaults for a command that has no risk tier (generic / test command sets).
    lam: float = 0.10                 # friction strength
    margin: float = 0.10              # required lead of best over runner-up
    friction_mode: str = "score"      # "score" | "margin"
    margin_mu: float = 0.10           # friction_mode="margin": extra margin per unit friction
    min_score: float = 0.20           # best must reach this, or nothing happens
    plausible_share: float = 0.15     # keep options with >= 15% of that input's best probability
    max_commands: int = 3
    max_targets: int = 5
    friction_sigma: float = 2.5       # crowding radius, in multiples of target radius
    min_quality: float = 0.05
    # Cross-modal disagreement: voice names one part while the hand points at another.
    conflict_check: bool = True
    conflict_min_p: float = 0.7       # each side must be this sure of its own part
    conflict_modalities: Tuple[str, ...] = ("voice", "gesture")   # gaze wanders, so not gaze
    # Which risk tiers ASK when voice and pointing clearly disagree. Default: all of them (the conflict
    # trials are designed around that). The demo scene uses DEMO_CONFLICT_ASK_TIERS: safe commands let the
    # equation pick the winner (19 Dec, Varun: "shouldn't it go through the whole equation and select the
    # appropriate one?"), while a wrong guess on remove / replace / tighten / sign-off / reset changes the
    # engine, so those still ask. "default" = commands without a tier (generic test sets).
    conflict_ask_tiers: Tuple[str, ...] = ("safe", "high", "default")
    # Time alignment: evidence far (in time) from the reference moment counts less.
    sigma_t: float = 0.8              # seconds
    # Signal gate: the inputs together must carry at least this much (sum of u_k).
    signal_min: float = 0.225         # = 0.45 x 0.5: voice alone needs the same quality as with 0.5 / 0.25
    tiers: Dict[str, Dict[str, float]] = field(default_factory=lambda: {
        "safe": {"lam": 0.06, "min": 0.18, "margin": 0.08},
        "high": {"lam": 0.12, "min": 0.32, "margin": 0.15}})
    command_tier: Dict[str, str] = field(default_factory=lambda: {
        **{c: "safe" for c in SAFE_COMMANDS}, **{c: "high" for c in HIGH_COMMANDS}})

    def tier(self, command: Optional[str]) -> Tuple[str, float, float, float]:
        """(tier name, lambda_c, Min_c, Margin_c) for a command."""
        name = self.command_tier.get(command or "")
        t = self.tiers.get(name) if name else None
        if t is None:
            return "default", self.lam, self.min_score, self.margin
        return name, t["lam"], t["min"], t["margin"]


def _normalise(d: Dict[str, float]) -> Dict[str, float]:
    total = sum(max(v, 0.0) for v in d.values())
    if total <= 0:
        return {k: 1.0 / len(d) for k in d} if d else {}
    return {k: max(v, 0.0) / total for k, v in d.items()}


def _plausible(dist: Optional[Dict[str, float]], share: float) -> List[str]:
    if not dist:
        return []
    top = max(dist.values())
    if top <= 0:
        return []
    return [k for k, v in dist.items() if v >= share * top]


def compute_friction(targets: Sequence[Target], sigma_mult: float = 2.5) -> Dict[str, float]:
    """F(t) = 1 - exp(-sum_u exp(-d^2 / (2 s^2))), s = sigma_mult * max(r_t, r_u).

    0 for an isolated target, approaching 1 as more targets crowd close around it.
    """
    out: Dict[str, float] = {}
    for t in targets:
        crowd = 0.0
        for u in targets:
            if u.id == t.id:
                continue
            s = sigma_mult * max(t.r, u.r, 1e-3)
            d2 = (t.x - u.x) ** 2 + (t.y - u.y) ** 2
            crowd += math.exp(-d2 / (2 * s * s))
        out[t.id] = 1.0 - math.exp(-crowd)
    return out


WeightFn = Callable[[Dict[str, ModalityEvidence], Dict[str, float]], Dict[str, float]]


def rule_weights(evidence: Dict[str, ModalityEvidence], base: Dict[str, float],
                 min_quality: float = 0.05) -> Dict[str, float]:
    """w_k = base_k * quality_k for inputs that are present, renormalised to sum to 1."""
    raw = {}
    for k in MODALITIES:
        ev = evidence.get(k)
        q = ev.quality if (ev is not None and ev.present) else 0.0
        raw[k] = base.get(k, 0.0) * (q if q >= min_quality else 0.0)
    total = sum(raw.values())
    if total <= 0:
        return {k: 0.0 for k in MODALITIES}
    return {k: v / total for k, v in raw.items()}


def time_factor(t_ref: Optional[float], t_k: Optional[float], sigma_t: float) -> float:
    """exp(-(t_ref - t_k)^2 / (2 sigma_t^2)); 1 when either time is unknown (typed input, old logs)."""
    if t_ref is None or t_k is None or sigma_t <= 0:
        return 1.0
    return math.exp(-((t_ref - t_k) ** 2) / (2.0 * sigma_t * sigma_t))


def signal_weights(evidence: Dict[str, ModalityEvidence], base: Dict[str, float], t_ref: Optional[float],
                   sigma_t: float = 0.8, min_quality: float = 0.05
                   ) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    """u_k = w_k * r_k * time factor (0 if absent or r_k < min_quality).

    Returns (u, w~ = u / sum u, time factors). w~ is all zeros when there is no signal at all.
    """
    u: Dict[str, float] = {}
    tf: Dict[str, float] = {}
    for k in MODALITIES:
        ev = evidence.get(k)
        r = ev.quality if (ev is not None and ev.present) else 0.0
        tf[k] = time_factor(t_ref, ev.t if ev is not None else None, sigma_t) if ev is not None else 0.0
        u[k] = base.get(k, 0.0) * r * tf[k] if r >= min_quality else 0.0
    total = sum(u.values())
    w = {k: (v / total if total > 0 else 0.0) for k, v in u.items()}
    return u, w, tf


class ScoringEngine:
    def __init__(self, commands: Iterable[CommandSpec], config: Optional[EngineConfig] = None,
                 weight_fn: Optional[WeightFn] = None) -> None:
        self.commands: Dict[str, CommandSpec] = {c.name: c for c in commands}
        self.cfg = config or EngineConfig()
        self.weight_fn = weight_fn
        self._episode = 0

    # ------------------------------------------------------------------ candidates
    def candidates(self, evidence: Dict[str, ModalityEvidence], targets: Sequence[Target]
                   ) -> Tuple[List[Candidate], List[str], List[str]]:
        cfg = self.cfg
        valid_cmds = set(self.commands)
        # Every known part can be NAMED, even one hidden behind another in the 3-D view; `selectable`
        # (on screen and unoccluded) only limits pointing and gaze, which evidence.py already applies.
        valid_tgts = {t.id for t in targets}
        cmd_votes: Dict[str, float] = {}
        tgt_votes: Dict[str, float] = {}
        for ev in evidence.values():
            if not ev.present:
                continue
            if ev.command_probs:
                cp = _normalise({c: p for c, p in ev.command_probs.items() if c in valid_cmds})
                for c in _plausible(cp, cfg.plausible_share):
                    cmd_votes[c] = cmd_votes.get(c, 0.0) + cp[c]
            if ev.target_probs:
                tp = _normalise({t: p for t, p in ev.target_probs.items() if t in valid_tgts})
                for t in _plausible(tp, cfg.plausible_share):
                    tgt_votes[t] = tgt_votes.get(t, 0.0) + tp[t]
        cmds = sorted(cmd_votes, key=cmd_votes.get, reverse=True)[: cfg.max_commands]
        tgts = sorted(tgt_votes, key=tgt_votes.get, reverse=True)[: cfg.max_targets]
        cands: List[Candidate] = []
        for c in cmds:
            if self.commands[c].needs_target:
                cands.extend(Candidate(c, t) for t in tgts)
            else:
                cands.append(Candidate(c, None))
        return cands, cmds, tgts

    # ------------------------------------------------------------------ P_k(i)
    @staticmethod
    def consensus(evidence: Dict[str, ModalityEvidence], weights: Dict[str, float], cmds: Sequence[str],
                  tgts: Sequence[str]) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Weighted average of the opinions that exist, per factor (uniform if nobody has one).

        A modality with no opinion on a factor uses this instead of a uniform guess, so being
        silent ("mark *this*" says nothing about which part) never counts as disagreeing.
        """
        def avg(get) -> Dict[str, float]:
            acc: Dict[str, float] = {}
            total = 0.0
            for k, ev in evidence.items():
                d = get(ev)
                w = weights.get(k, 0.0)
                if not ev.present or not d or w <= 0:
                    continue
                keys = cmds if d is ev.command_probs else tgts
                nd = _normalise({x: d.get(x, 0.0) for x in keys})
                if not nd:
                    continue
                total += w
                for x, p in nd.items():
                    acc[x] = acc.get(x, 0.0) + w * p
            return {x: v / total for x, v in acc.items()} if total > 0 else {}
        pc = avg(lambda e: e.command_probs) or ({c: 1.0 / len(cmds) for c in cmds} if cmds else {})
        pt = avg(lambda e: e.target_probs) or ({t: 1.0 / len(tgts) for t in tgts} if tgts else {})
        return pc, pt

    @staticmethod
    def modality_probs(ev: ModalityEvidence, cands: Sequence[Candidate], cmds: Sequence[str],
                       tgts: Sequence[str], default_cmd: Optional[Dict[str, float]] = None,
                       default_tgt: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        """P_k over the candidate set, factored as command x target, summing to 1.

        A factor this modality has no opinion on uses `default_*` (the others' consensus),
        or uniform when no default is given.
        """
        if not cands:
            return {}
        pc = _normalise({c: ev.command_probs.get(c, 0.0) for c in cmds}) if ev.command_probs else {}
        if not pc:
            pc = dict(default_cmd) if default_cmd else {c: 1.0 / len(cmds) for c in cmds}
        pt: Dict[str, float] = {}
        if tgts:
            pt = _normalise({t: ev.target_probs.get(t, 0.0) for t in tgts}) if ev.target_probs else {}
            if not pt:
                pt = dict(default_tgt) if default_tgt else {t: 1.0 / len(tgts) for t in tgts}
        raw = {}
        for cand in cands:
            raw[cand.key] = pc.get(cand.command, 0.0) * (pt.get(cand.target, 0.0) if cand.target else 1.0)
        return _normalise(raw)

    def _conflict(self, evidence, weights, tgts, scored, best):
        """Voice and pointing each clearly favour a different part -> (cand_a, cand_b, detail)."""
        cfg = self.cfg
        if best.candidate.target is None:
            return None
        tops: Dict[str, Tuple[str, float]] = {}
        for k in cfg.conflict_modalities:
            ev = evidence.get(k)
            if ev is None or not ev.present or not ev.target_probs or weights.get(k, 0.0) < 0.15:
                continue
            tp = _normalise({t: ev.target_probs.get(t, 0.0) for t in tgts})
            if tp:
                t, p = max(tp.items(), key=lambda kv: kv[1])
                if p >= cfg.conflict_min_p:
                    tops[k] = (t, round(p, 3))
        if len(tops) < 2 or len({t for t, _ in tops.values()}) < 2:
            return None
        cmd = best.candidate.command
        by_key = {c.candidate.key: c for c in scored}
        picks = [by_key.get(f"{cmd}:{t}") for t, _ in tops.values()]
        if any(p is None for p in picks):
            return None
        a, b = sorted(picks, key=lambda c: c.score, reverse=True)
        return a, b, {k: {"target": t, "p": p} for k, (t, p) in tops.items()}

    # ------------------------------------------------------------------ decision
    def decide(self, evidence: Dict[str, ModalityEvidence], targets: Sequence[Target],
               g_toggle: float = 1.0, i_intent: float = 1.0, operator_verified: bool = True,
               now: Optional[float] = None, t_ref: Optional[float] = None) -> Decision:
        """t_ref: the moment the user referred to (deictic word, else gesture, else speech start);
        each input's evidence time is ModalityEvidence.t. Either unknown = no time weighting."""
        cfg = self.cfg
        self._episode += 1
        now = time.perf_counter() if now is None else now
        gates = {"G_toggle": float(g_toggle), "I_intent": float(i_intent)}
        cands, cmds, tgts = self.candidates(evidence, targets)
        u, weights, tfac = signal_weights(evidence, cfg.base_weights, t_ref, cfg.sigma_t, cfg.min_quality)
        signal = sum(u.values())
        if self.weight_fn is not None and signal > 0:
            weights = self.weight_fn(evidence, cfg.base_weights)
        tier0 = cfg.tier(cmds[0] if cmds else None)
        base_extra = {"u": {k: round(v, 4) for k, v in u.items()}, "signal": round(signal, 4),
                      "signal_min": cfg.signal_min, "time_factor": {k: round(v, 3) for k, v in tfac.items()},
                      "sigma_t": cfg.sigma_t, "tier": tier0[0], "min_score": tier0[2],
                      "required_margin": tier0[3]}

        def empty(kind: str, reason: str, extra=None) -> Decision:
            return Decision(kind, reason, None, None, [], weights, gates, tier0[1], tier0[3], 0.0,
                            self._episode, now, {**base_extra, **(extra or {})})

        if g_toggle * i_intent <= 0:
            return empty("ignore", "system is off" if g_toggle <= 0 else "movement judged unintentional")
        if not cmds:
            return empty("ignore", "no command recognised")
        if signal < cfg.signal_min:
            return empty("ignore", "signal too weak", {"ask": "repeat"})
        needs_target = [c for c in cmds if self.commands[c].needs_target]
        if needs_target and not tgts and len(needs_target) == len(cmds):
            return empty("clarify", "which part?", {"ask": "target", "command": cmds[0]})

        friction = compute_friction(targets, cfg.friction_sigma)
        pc_all, pt_all = self.consensus(evidence, weights, cmds, tgts)
        probs = {k: self.modality_probs(ev, cands, cmds, tgts, pc_all, pt_all)
                 for k, ev in evidence.items() if ev.present}
        scored: List[CandidateScore] = []
        for cand in cands:
            p = {k: probs.get(k, {}).get(cand.key, 0.0) for k in MODALITIES}
            f = friction.get(cand.target, 0.0) if cand.target else 0.0
            s = sum(weights.get(k, 0.0) * p[k] for k in MODALITIES)
            if cfg.friction_mode == "score":
                s -= cfg.tier(cand.command)[1] * f
            scored.append(CandidateScore(cand, p, f, g_toggle * i_intent * s))
        scored.sort(key=lambda c: c.score, reverse=True)
        best = scored[0]
        runner = scored[1] if len(scored) > 1 else None
        lead = best.score - (runner.score if runner else 0.0)
        tier_name, lam_c, min_c, margin_c = cfg.tier(best.candidate.command)   # the best candidate's tier
        need = margin_c
        if cfg.friction_mode == "margin":
            need += cfg.margin_mu * max(best.friction, runner.friction if runner else 0.0)
        extra = {**base_extra, "tier": tier_name, "min_score": min_c, "required_margin": round(need, 4),
                 "candidates": len(cands)}

        def make(kind: str, reason: str) -> Decision:
            return Decision(kind, reason, best, runner, scored, weights, gates, lam_c, margin_c,
                            lead, self._episode, now, extra)

        conflict = self._conflict(evidence, weights, tgts, scored, best) if cfg.conflict_check else None
        resolved = False
        if conflict is not None:
            a, b, tops = conflict
            extra["conflict"] = tops
            if cfg.tier(best.candidate.command)[0] in cfg.conflict_ask_tiers:
                rest = [c for c in scored if c is not a and c is not b]
                return Decision("clarify", "inputs disagree", a, b, [a, b] + rest, weights, gates, lam_c,
                                margin_c, a.score - b.score, self._episode, now, extra)
            resolved = True                      # safe command: the weighted scores below decide
            extra["conflict_resolved"] = "equation"
        # Close call between two candidates that together are convincing: ask, don't drop it.
        if runner is not None and lead < need and best.score + runner.score >= min_c:
            return make("clarify", "top two too close")
        if best.score < min_c:
            return make("ignore", "not confident enough")
        spec = self.commands[best.candidate.command]
        if spec.operator_only and not operator_verified:
            return make("ignore", "operator verification required")
        voice_cmd = evidence.get("voice")
        voice_said_cmd = bool(voice_cmd and voice_cmd.present and voice_cmd.command_probs)
        if spec.destructive or (spec.confirm_if_gesture_only and not voice_said_cmd):
            return make("confirm", "needs confirmation")
        return make("execute", "inputs disagreed: the equation chose" if resolved else "clear winner")
