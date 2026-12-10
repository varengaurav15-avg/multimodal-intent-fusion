"""First-time users: notice a new face, offer a one-minute setup, give friendly feedback per take.

Nobody has to set anything up: the base gesture model is trained on other people and works for
strangers (scored that way: leave-one-person-out). The quick setup is an optional boost:
Face ID (so the system knows who you are) plus 2 takes of each gesture with your usual hand.
Those takes become your personal prototypes (learning/enrollment.py), which pull the model
towards the way YOU do each gesture. It is designed to feel like a tutorial, not data collection:
every take gets instant feedback from the live recogniser.

StrangerWatch: a face that matches nobody, seen steadily for `hold_s`, triggers one offer.
The same face is never offered twice in a session (dismissing = "continue as guest").
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

# order = the order a newcomer learns them in: engage, aim, then the commands
QUICK_SETUP_GESTURES = ["wave", "point", "swipe_down", "peace", "loop", "swipe_left", "fist", "pinch_drag"]
QUICK_SETUP_TAKES = 2
SAME_FACE_COS = 0.45            # = face_id.MATCH_THRESHOLD: above this, two embeddings are one person
FACE_ID_SETUP_S = 20

GESTURE_NAMES = {"wave": "wave", "point": "point", "swipe_down": "swipe down", "peace": "peace sign",
                 "loop": "loop", "swipe_left": "swipe left", "fist": "fist", "pinch_drag": "pinch and drag",
                 "none": "no gesture"}


def gesture_setup_seconds() -> int:
    from canvas_app.recording.recorder import WINDOW_S
    return round(sum(WINDOW_S[g] + 2.0 for g in QUICK_SETUP_GESTURES) * QUICK_SETUP_TAKES)  # + countdown


def setup_plan(hand: str = "right") -> Dict[str, object]:
    from canvas_app.recording.recorder import INSTRUCTIONS, WINDOW_S
    steps = [{"label": g, "name": GESTURE_NAMES[g], "takes": QUICK_SETUP_TAKES, "hand": hand,
              "seconds": WINDOW_S[g], "instruction": INSTRUCTIONS[g]} for g in QUICK_SETUP_GESTURES]
    return {"steps": steps, "estimated_seconds": gesture_setup_seconds(), "hand": hand}


def take_feedback(expected: str, recognized: Optional[str], model_ready: bool) -> Dict[str, object]:
    """Friendly words for one take. The take is kept either way: a take the model misread is
    exactly what the personal prototypes are for."""
    if not model_ready:
        return {"recognized": None, "match": None, "message": "Got it."}
    if recognized == expected:
        return {"recognized": recognized, "match": True, "message": "Got it. That one was recognised."}
    if recognized is None:
        return {"recognized": None, "match": False,
                "message": "Saved. Try the next one a little bigger and smoother."}
    return {"recognized": recognized, "match": False,
            "message": f"Saved. It looked a bit like {GESTURE_NAMES.get(recognized, recognized)}; "
                       "your setup will teach it the difference."}


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float64)
    return v / (np.linalg.norm(v) + 1e-9)


@dataclass
class StrangerWatch:
    hold_s: float = 3.0            # unknown face steadily in view this long before offering
    max_gap_s: float = 1.0         # a longer gap (face lost / someone identified) restarts the clock
    offered: List[np.ndarray] = field(default_factory=list)
    _since: Optional[float] = None
    _last: Optional[float] = None
    _embs: List[np.ndarray] = field(default_factory=list)

    def reset(self) -> None:
        self._since = self._last = None
        self._embs = []

    def observe(self, emb: Optional[np.ndarray], identified: bool, t: float, busy: bool = False
                ) -> Optional[Dict[str, object]]:
        """One Face ID observation. Returns the offer (once per new face), else None."""
        if identified or busy or emb is None:
            self.reset()
            return None
        if self._last is None or t - self._last > self.max_gap_s:
            self._since, self._embs = t, []
        self._last = t
        e = _unit(emb)
        if self._embs and float(e @ _unit(np.mean(self._embs, 0))) < SAME_FACE_COS:
            self._since, self._embs = t, []           # a different stranger stepped in
        self._embs.append(e)
        if self._since is None or t - self._since < self.hold_s:
            return None
        face = _unit(np.mean(self._embs, 0))
        if any(float(face @ o) >= SAME_FACE_COS for o in self.offered):
            return None
        self.offered.append(face)
        return {"offer": "setup", "title": "New here?",
                "message": "Set up Face ID and your gestures in about a minute, or continue as a guest.",
                "estimated_seconds": gesture_setup_seconds() + FACE_ID_SETUP_S}
