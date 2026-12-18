"""Shared types for Stage 1 (gating) and Stage 2 (conflict resolution).

A *candidate action* is a (command, target) pair. Global commands such as undo have
target None. Every input (voice v, gesture g, gaze z) describes what it knows as two
factors, so an input never has to pretend to know something it does not:

    P_k(i) = P_k(command_i) * P_k(target_i | command_i)

An input with no opinion on one factor gives a uniform distribution for it. A uniform
factor adds the same amount to every competing candidate, so it cannot tip the choice
between them (this replaces the old "uninformative input gets weight 0" special case).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class CommandSpec:
    name: str
    needs_target: bool = True
    destructive: bool = False          # always needs a spoken confirmation
    operator_only: bool = False        # needs the verified operator's face in view
    confirm_if_gesture_only: bool = False
    description: str = ""
    synonyms: Tuple[str, ...] = ()


@dataclass
class Target:
    """Something the user can act on, as currently drawn on screen."""
    id: str
    name: str
    x: float                     # screen position, 0..1 (x right, y down)
    y: float
    r: float = 0.03              # on-screen radius, 0..1 of screen width
    aliases: Tuple[str, ...] = ()
    group: str = ""
    selectable: bool = True


@dataclass
class Candidate:
    command: str
    target: Optional[str]        # target id, or None for global commands

    @property
    def key(self) -> str:
        return f"{self.command}:{self.target or '*'}"


@dataclass
class ModalityEvidence:
    """What one input (voice, gesture or gaze) says about the current command episode.

    command_probs: P_k(command) over command names; None = no opinion (uniform).
    target_probs:  P_k(target) over target ids;     None = no opinion (uniform).
    quality:       0..1 reliability r_k of this input right now (noise, tracking, face...)
    t:             when this evidence happened (perf_counter s); None = unknown (no time weighting)
    """
    name: str                                     # "voice" | "gesture" | "gaze"
    command_probs: Optional[Dict[str, float]] = None
    target_probs: Optional[Dict[str, float]] = None
    quality: float = 1.0
    present: bool = True
    detail: Dict[str, object] = field(default_factory=dict)
    t: Optional[float] = None

    @property
    def informative(self) -> bool:
        return self.present and (self.command_probs is not None or self.target_probs is not None)


@dataclass
class CandidateScore:
    candidate: Candidate
    p: Dict[str, float]          # per modality P_k(i)
    friction: float
    score: float

    def as_dict(self) -> Dict[str, object]:
        return {"command": self.candidate.command, "target": self.candidate.target,
                "key": self.candidate.key, "p": {k: round(v, 4) for k, v in self.p.items()},
                "friction": round(self.friction, 4), "score": round(self.score, 4)}


@dataclass
class Decision:
    """Outcome of one command episode, with everything the equation panel shows."""
    kind: str                    # "execute" | "clarify" | "confirm" | "ignore"
    reason: str
    best: Optional[CandidateScore]
    runner_up: Optional[CandidateScore]
    ranked: List[CandidateScore]
    weights: Dict[str, float]
    gates: Dict[str, float]      # G_toggle, I_intent
    lam: float
    margin: float
    lead: float
    episode_id: int = 0
    t: float = 0.0
    extra: Dict[str, object] = field(default_factory=dict)

    def as_dict(self, top_k: int = 4) -> Dict[str, object]:
        return {
            "episode": self.episode_id, "t": self.t, "kind": self.kind, "reason": self.reason,
            "best": self.best.as_dict() if self.best else None,
            "runner_up": self.runner_up.as_dict() if self.runner_up else None,
            "ranked": [c.as_dict() for c in self.ranked[:top_k]],
            "weights": {k: round(v, 4) for k, v in self.weights.items()},
            "gates": self.gates, "lambda": self.lam, "margin": self.margin,
            "lead": round(self.lead, 4), "extra": self.extra,
        }
