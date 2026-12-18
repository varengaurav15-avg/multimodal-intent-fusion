"""The assistant speaks up on its own: safety alerts, guidance and offers.

Detection is plain rules (fast, predictable, testable); the wording is fixed templates, so a
proactive message can never contain an invented number. Each nudge may carry a suggested action:
the runtime turns it into a yes/no question ("Want me to open it?" + yes / thumbs up), and the
action still goes through the normal rules (confirmation for destructive commands, operator-only).

What triggers a nudge (highest priority first):
  safety   a sensor goes over its limit (again after 5 min if it stays over; "back within limits"
           once it drops 5 units below); the step that just became current has a warning
  welcome  someone signs in (named user: what is open and what's next; guest: what to say)
  progress a fault is finished: what's next, offered as an action; all faults done: report
  focus    the user dwells on a faulty part (gaze or pointer) for 2.5 s without acting: offer to inspect
  idle     nothing has happened for 75 s while a step is open: say the next step, once per step
  coach    the user is struggling (the same problem twice within a minute: talking without "Hey
           Nova", asked "which part?", parts too close to tell apart, not heard): one short tip on
           how to do it, at most every 3 minutes per problem and 3 times per session (13 Dec)
Never while the system is busy (enrolment, calibration, recording, liveness, an open question,
the user talking, an answer being spoken). Non-safety nudges need 25 s since the last one and
4 s since the user's last action. "Be quiet" mutes everything except safety.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

SAFETY, WELCOME, PROGRESS, FOCUS, IDLE, COACH = "safety", "welcome", "progress", "focus", "idle", "coach"

# struggle kind -> (times within the window that count as struggling, window s, tip). {name} = assistant.
COACH_TIPS: Dict[str, Tuple[int, float, str]] = {
    "not_called": (2, 40.0, "I only listen when you look at the screen or call me. Face the screen "
                            "and say it, or start with Hey {name}, like: Hey {name}, inspect fan blade 7."),
    "which_part": (2, 60.0, "Tip: point at a part and hold still until the ring fills. It stays selected, "
                            "then say Hey {name} and the action, or make the gesture."),
    "close_parts": (2, 60.0, "Those parts sit close together. Hold your point until the ring fills, "
                             "or say the part's name, like fan case bolt 4."),
    "not_heard": (2, 60.0, "I'm having trouble hearing you. Try a little closer to the laptop, "
                           "and say it in a few words, like: Hey {name}, mark this."),
    "gesture_unsure": (2, 60.0, "I couldn't read that gesture. Make it a bit bigger and slower, "
                                "or say it instead, starting with Hey {name}."),
}
COACH_EVERY_S = 180.0
COACH_MAX = 3


@dataclass
class Nudge:
    kind: str
    text: str
    priority: int                                 # 2 safety, 1 offer, 0 info
    suggestion: Optional[Tuple[str, Optional[str]]] = None   # (command, part) to offer
    key: str = ""


@dataclass
class ProactiveContext:
    work: Dict[str, Any]                          # WorkOrder.state()
    part_names: Dict[str, str]
    user_id: str = "guest"
    user_name: str = "Guest"
    present: bool = True                          # a face is in view
    engaged: bool = True                          # G_toggle on
    busy: bool = False
    focus: Optional[str] = None                   # part under gaze/pointer
    focus_s: float = 0.0                          # how long it has been there


@dataclass
class ProactiveMonitor:
    min_gap_s: float = 25.0
    safety_gap_s: float = 6.0
    quiet_after_activity_s: float = 4.0
    idle_s: float = 75.0
    dwell_s: float = 2.5
    realert_s: float = 300.0
    hysteresis: float = 5.0
    muted: bool = False
    last_said: float = -1e9
    last_activity: float = 0.0
    _alerted: Dict[str, float] = field(default_factory=dict)     # sensor -> when we last warned
    _said: Set[str] = field(default_factory=set)
    _focus_said: Dict[str, float] = field(default_factory=dict)
    _struggles: Dict[str, List[float]] = field(default_factory=dict)
    _tipped: Dict[str, List[float]] = field(default_factory=dict)
    name: str = "Nova"
    wake_word: bool = False                       # speech needs "Hey <name>" first: say so when greeting
    _done: Optional[Set[str]] = None
    _step_key: Optional[str] = None
    _user: Optional[str] = None

    def note_activity(self, t: float) -> None:
        self.last_activity = t

    def note_struggle(self, kind: str, t: float) -> None:
        """Something went wrong for the user (see COACH_TIPS); the coach rule decides when to help."""
        if kind in COACH_TIPS:
            self._struggles.setdefault(kind, []).append(t)

    def reset(self) -> None:
        """Work order reset: forget what was said about the job (sensor alerts too)."""
        self._alerted.clear()
        self._said = {k for k in self._said if k.startswith("welcome:")}
        self._focus_said.clear()
        self._done, self._step_key = None, None

    # ------------------------------------------------------------------ main
    def check(self, now: float, ctx: ProactiveContext) -> Optional[Nudge]:
        if not ctx.present or ctx.busy or now - self.last_said < self.safety_gap_s:
            return None                               # (checked first: the rules below record what they say)
        if ctx.engaged and not self.muted:
            hello = self._welcome(now, ctx)       # greet first, then any alert a few seconds later
            if hello is not None:
                return self._say(now, hello)
        found = self._safety(now, ctx)
        if found is not None:
            return self._say(now, found)
        self._track_progress_state(ctx)               # keep bookkeeping current even when quiet
        if not self.muted:
            tip = self._coach(now)                     # a struggling user needs help now, not in 25 s
            if tip is not None:
                return self._say(now, tip)
        if self.muted or not ctx.engaged:
            return None
        if now - self.last_said < self.min_gap_s or now - self.last_activity < self.quiet_after_activity_s:
            return None
        for rule in (self._progress, self._focus, self._idle):
            n = rule(now, ctx)
            if n is not None:
                return self._say(now, n)
        return None

    def _say(self, now: float, n: Nudge) -> Nudge:
        self.last_said = now
        if n.key:
            self._said.add(n.key)
        return n

    # ------------------------------------------------------------------ rules
    def _safety(self, now: float, ctx: ProactiveContext) -> Optional[Nudge]:
        sensors = ctx.work.get("sensors") or {}
        open_faults = {f["part"] for f in ctx.work.get("faults", []) if not f.get("done")}
        for pid, r in sensors.items():
            if not r:
                continue
            name = ctx.part_names.get(pid, pid)
            over = r["value"] - r["limit"]
            if over > 0:
                last = self._alerted.get(pid)
                if last is None or now - last >= self.realert_s:
                    self._alerted[pid] = now
                    text = (f"Heads up: {name} is reading {r['value']:.0f} {r['unit']}, "
                            f"{over:.0f} over its {r['limit']:.0f} limit.")
                    sugg = None
                    if pid in open_faults and ctx.work.get("selected") != pid:
                        text += " It's on the work order. Want me to open it?"
                        sugg = ("inspect", pid)
                    return Nudge(SAFETY, text, 2, sugg, f"sensor:{pid}:{int(now)}")
            elif pid in self._alerted and r["value"] < r["limit"] - self.hysteresis:
                del self._alerted[pid]
                return Nudge(SAFETY, f"{name} is back within limits at {r['value']:.0f} {r['unit']}.", 0, None,
                             f"sensor_ok:{pid}:{int(now)}")
        step = ctx.work.get("current_step")
        key = self._current_step_key(ctx)
        if step and step.get("warning") and key and f"warn:{key}" not in self._said:
            return Nudge(SAFETY, f"Before you {step['text'][0].lower() + step['text'][1:]}: {step['warning']}",
                         2, None, f"warn:{key}")
        return None

    def _welcome(self, now: float, ctx: ProactiveContext) -> Optional[Nudge]:
        key = f"welcome:{ctx.user_id}"
        if key in self._said:
            return None
        faults = ctx.work.get("faults", [])
        left = [f for f in faults if not f.get("done")]
        step = ctx.work.get("current_step")
        nxt = f" Next step: {step['text']}." if step else ""
        if ctx.user_id == "guest" and self.wake_word:
            text = (f"Hi, I'm {self.name}, your maintenance assistant. Say \"Hey {self.name}\" and tell me "
                    "what to do, or point at a part and hold still to select it.")
        elif ctx.user_id == "guest":
            text = ("Hi, I'm your maintenance assistant. Point at a part and tell me what to do, "
                    "or just ask me anything about the job.")
        elif left:
            text = f"{greeting()}, {ctx.user_name}. {_count(len(left), 'fault')} still open.{nxt}"
        else:
            text = f"{greeting()}, {ctx.user_name}. Every fault on this work order is signed off."
        return Nudge(WELCOME, text, 0, None, key)

    def _track_progress_state(self, ctx: ProactiveContext) -> None:
        if self._done is None:
            self._done = {f["part"] for f in ctx.work.get("faults", []) if f.get("done")}

    def _progress(self, now: float, ctx: ProactiveContext) -> Optional[Nudge]:
        faults = ctx.work.get("faults", [])
        done = {f["part"] for f in faults if f.get("done")}
        prev = self._done if self._done is not None else done
        self._done = done
        new = sorted(done - prev)
        if not new:
            return None
        finished = ctx.part_names.get(new[0], new[0])
        left = [f for f in faults if not f.get("done")]
        if not left:
            return Nudge(PROGRESS, f"{finished} is done, and that was the last fault. "
                                   "The maintenance report is ready.", 0, None, "all_done")
        nf = left[0]
        return Nudge(PROGRESS, f"{finished} is done. Next is the {nf['title'].lower()} on {nf['name']}. "
                               "Shall I open it?", 1, ("inspect", nf["part"]), f"next:{nf['part']}")

    def _focus(self, now: float, ctx: ProactiveContext) -> Optional[Nudge]:
        pid = ctx.focus
        if not pid or ctx.focus_s < self.dwell_s or ctx.work.get("selected") == pid:
            return None
        if now - self._focus_said.get(pid, -1e9) < 120.0:
            return None
        fault = next((f for f in ctx.work.get("faults", []) if f["part"] == pid and not f.get("done")), None)
        if fault is None:
            return None
        self._focus_said[pid] = now
        return Nudge(FOCUS, f"That's {fault['name']}: {fault['title'].lower()}. Want me to inspect it?", 1,
                     ("inspect", pid), f"focus:{pid}:{int(now)}")

    def _coach(self, now: float) -> Optional[Nudge]:
        for kind, (need, window, text) in COACH_TIPS.items():
            seen = [t for t in self._struggles.get(kind, []) if now - t <= window]
            self._struggles[kind] = seen
            tipped = self._tipped.setdefault(kind, [])
            if len(seen) < need or len(tipped) >= COACH_MAX or (tipped and now - tipped[-1] < COACH_EVERY_S):
                continue
            tipped.append(now)
            self._struggles[kind] = []
            return Nudge(COACH, text.format(name=self.name), 0, None, f"coach:{kind}:{int(now)}")
        return None

    def _idle(self, now: float, ctx: ProactiveContext) -> Optional[Nudge]:
        step = ctx.work.get("current_step")
        key = self._current_step_key(ctx)
        if not step or not key or now - self.last_activity < self.idle_s or f"idle:{key}" in self._said:
            return None
        spec = f" The spec is {step['spec']}." if step.get("spec") else ""
        return Nudge(IDLE, f"Whenever you're ready, the next step is: {step['text']}.{spec} "
                           "Ask me if you'd like help with it.", 0, None, f"idle:{key}")

    @staticmethod
    def _current_step_key(ctx: ProactiveContext) -> Optional[str]:
        active = ctx.work.get("active")
        f = next((f for f in ctx.work.get("faults", []) if f["part"] == active), None)
        return f"{active}:{f['step']}" if f is not None and not f.get("done") else None


def greeting(hour: Optional[int] = None) -> str:
    h = time.localtime().tm_hour if hour is None else hour
    return "Good morning" if 5 <= h < 12 else ("Good afternoon" if 12 <= h < 17 else
                                               ("Good evening" if 17 <= h < 23 else "Welcome back"))


def _count(n: int, word: str) -> str:
    return f"{['No', 'One', 'Two', 'Three', 'Four', 'Five'][n] if n < 6 else n} {word}{'' if n == 1 else 's'}"
