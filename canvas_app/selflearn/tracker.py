"""Learning from what happens after a decision (17 Dec).

Every decision is followed until its outcome is known:
- executed and not undone within SETTLE_S        -> right (the executed candidate)
- confirm sheet answered yes / clarify option chosen -> executed, then the same SETTLE_S check
- undone within SETTLE_S, or a confirm answered no -> wrong
- expired, dropped, "which part?"                 -> unknown (nothing kept)

Right answers with at least two ranked candidates are appended to data/learned/outcomes.jsonl in the
trials format, so learning/train_weights.py can fit the trust weights on real use (--live).
A trained gesture behind a right decision becomes a training clip of that gesture; behind a wrong one, a
"none" clip (it fired when it should not have). Clips: data/clips/auto_<person>/<label>/, hand landmarks only.
Misheard words: a failed spoken command and a working repeat go to the WordLearner.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

log = logging.getLogger(__name__)

SETTLE_S = 15.0
MAX_CLIPS_PER_DAY = 300
MAX_CLIPS_PER_LABEL_DAY = 60
FAILED_REASONS = ("signal too weak", "no command recognised", "not confident enough")


@dataclass
class Item:
    episode: Any
    payload: Dict[str, Any]
    info: Dict[str, Any]
    user: str
    t: float
    gesture: Optional[Dict[str, Any]] = None      # label, frames, times, hand, aspect, command
    state: str = "open"                           # open | executed | done
    gt: Optional[Dict[str, Any]] = None           # the candidate taken as right
    deadline: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)


def person_id(user: str) -> str:
    """Folder / participant name: signed-in people by id, guests per day (many people, one bucket)."""
    safe = "".join(ch for ch in str(user or "guest") if ch.isalnum() or ch in "_-")[:40] or "guest"
    return f"guest_{time.strftime('%Y%m%d')}" if safe == "guest" else safe


class OutcomeTracker:
    def __init__(self, root: Optional[Path], gesture_to_command: Dict[str, str],
                 words: Any = None, on_learned: Callable[[str, Dict[str, Any]], None] = lambda k, d: None) -> None:
        self.root = Path(root) if root else None                  # project root; None = keep nothing on disk
        self.g2c = dict(gesture_to_command)
        self.words = words
        self.on_learned = on_learned
        self.items: List[Item] = []
        self._lock = threading.Lock()
        self._day = ""
        self._clips_today: Dict[str, int] = {}
        self.stats = {"right": 0, "wrong": 0, "outcomes": 0, "clips": 0, "none_clips": 0}

    # ------------------------------------------------------------------ inputs from the runtime
    def on_decision(self, payload: Dict[str, Any], info: Dict[str, Any], gesture: Any, user: str, now: float) -> None:
        kind, reason = payload.get("kind"), payload.get("reason", "")
        speech = info.get("speech")
        if self.words is not None and speech:
            if kind == "ignore" and reason in FAILED_REASONS:
                self.words.failed(speech, now, user)
            elif kind in ("execute", "confirm"):
                for heard, meant in self.words.succeeded(speech, now, user):
                    self.on_learned("word", {"heard": heard, "meant": meant})
        if kind not in ("execute", "confirm", "clarify") or not payload.get("best"):
            return
        if kind == "clarify" and (payload.get("extra") or {}).get("ask") == "target":
            return                                                   # "which part?": no candidates to judge
        g = None
        if gesture is not None and getattr(gesture, "source", "") == "model" and getattr(gesture, "frames", None):
            g = {"label": gesture.label, "frames": gesture.frames, "times": list(gesture.times),
                 "hand": gesture.hand, "aspect": getattr(gesture, "aspect", 4 / 3),
                 "command": self.g2c.get(gesture.label)}
        it = Item(payload.get("episode"), payload, info, user, now, g)
        if kind == "execute":
            it.state, it.gt, it.deadline = "executed", payload["best"], now + SETTLE_S
        with self._lock:
            self.items.append(it)
            del self.items[:-50]
        self.tick(now)

    def on_event(self, type_: str, payload: Dict[str, Any], now: float) -> None:
        if type_ == "pending":
            state, ep = payload.get("state"), payload.get("episode")
            with self._lock:
                it = next((x for x in reversed(self.items) if x.episode == ep and x.state == "open"), None)
            if it is None:
                return
            if state == "confirmed":
                it.state, it.gt, it.deadline = "executed", it.payload["best"], now + SETTLE_S
            elif state == "chosen":
                opts = payload.get("options") or []
                i = payload.get("index")
                if isinstance(i, int) and 0 <= i < len(opts):
                    key = f"{opts[i].get('command')}:{opts[i].get('target')}"
                    ranked = it.payload.get("ranked") or []
                    gt = next((c for c in ranked if c.get("key") == key), None)
                    if gt is not None:
                        it.state, it.gt, it.deadline = "executed", gt, now + SETTLE_S
                    else:
                        it.state = "done"
            elif state == "cancelled":
                self._finish(it, right=False)
            elif state in ("expired", "dropped"):
                it.state = "done"
        elif type_ == "action" and payload.get("command") == "undo" and payload.get("ok"):
            with self._lock:
                it = next((x for x in reversed(self.items) if x.state == "executed" and now <= x.deadline), None)
            if it is not None:
                self._finish(it, right=False)
        self.tick(now)

    def tick(self, now: float) -> None:
        with self._lock:
            due = [x for x in self.items if x.state == "executed" and now > x.deadline]
        for it in due:
            self._finish(it, right=True)

    # ------------------------------------------------------------------ outcomes
    def _finish(self, it: Item, right: bool) -> None:
        if it.state == "done":
            return
        it.state = "done"
        self.stats["right" if right else "wrong"] += 1
        executed = it.gt or it.payload.get("best") or {}
        if right and len(it.payload.get("ranked") or []) >= 2:
            self._append_outcome(it)
        g = it.gesture
        if g and g.get("command") and g["command"] == executed.get("command"):
            self._save_clip(it, g["label"] if right else "none")

    def _append_outcome(self, it: Item) -> None:
        if self.root is None:
            return
        row = {"participant": person_id(it.user), "gt_key": (it.gt or {}).get("key"), "source": "live",
               "wall": time.strftime("%Y-%m-%d %H:%M:%S"),
               "result": {"decision": it.payload, "info": {"evidence": it.info.get("evidence", {})}}}
        try:
            p = self.root / "data" / "learned" / "outcomes.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, default=str) + "\n")
            self.stats["outcomes"] += 1
        except OSError:
            pass

    def _save_clip(self, it: Item, label: str) -> None:
        if self.root is None:
            return
        day = time.strftime("%Y%m%d")
        if day != self._day:
            self._day, self._clips_today = day, {}
        if (sum(self._clips_today.values()) >= MAX_CLIPS_PER_DAY
                or self._clips_today.get(label, 0) >= MAX_CLIPS_PER_LABEL_DAY):
            return
        g = it.gesture or {}
        frames = [np.asarray(f, np.float32) for f in g.get("frames") or [] if f is not None]
        times = g.get("times") or []
        if len(frames) < 8 or len(frames) != len(times):
            return
        try:
            from canvas_app.learning.dataset import save_clip
            who = person_id(it.user)
            path = (self.root / "data" / "clips" / f"auto_{who}" / label
                    / f"{time.strftime('%Y%m%d_%H%M%S')}_{int(it.t * 1000) % 100000}.npz")
            save_clip(path, np.stack(frames), np.asarray(times, np.float64) - float(times[0]),
                      str(g.get("hand", "right")).title(), label, f"auto_{who}", float(g.get("aspect", 4 / 3)))
            self._clips_today[label] = self._clips_today.get(label, 0) + 1
            self.stats["clips" if label != "none" else "none_clips"] += 1
            self.on_learned("clip", {"label": label, "from": it.gesture.get("label") if it.gesture else None})
        except Exception:  # noqa: BLE001 - learning must never break the app
            log.exception("could not save a learned clip")
