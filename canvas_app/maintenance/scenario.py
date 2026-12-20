"""Hands-free AR maintenance scenario: a generic demo turbofan ("TF-1").

All engine data here (part numbers, torque values, sensor readings) is FICTIONAL demo data
for a fictional engine. It is not taken from, and must not be presented as, any real
manufacturer's documentation.

This module is the single source of truth for the scene: the front end builds the 3D engine
from `catalog()` (one mesh per part id), and the backend uses the same ids for speech, the
scoring engine, the work order and the report.
"""
from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

from canvas_app.fusion.types import CommandSpec

N_BLADES, N_BOLTS, N_EGT, N_CONNECTORS = 18, 12, 4, 6

COMMANDS: List[CommandSpec] = [
    CommandSpec("inspect", description="look closely at a part, show its details and live sensor data",
                synonyms=("check", "look at", "show me", "examine", "zoom in on", "what about", "focus on",
                          "go to", "take me to", "open", "select", "pick", "find", "show")),
    CommandSpec("remove", description="remove / take out a part", confirm_if_gesture_only=True,
                synonyms=("take out", "get rid of", "delete", "bin", "detach", "pull out", "take off")),
    CommandSpec("replace", description="install a new part in place of this one",
                synonyms=("install", "swap", "put in a new", "fit a new", "replace with new", "change")),
    CommandSpec("tighten", description="tighten / torque a bolt or connector to spec",
                synonyms=("torque", "secure", "fasten", "tighten up")),
    CommandSpec("mark", description="flag a part as a finding for the report",
                synonyms=("flag", "tag", "note", "mark up", "highlight")),
    CommandSpec("explode", needs_target=False, description="exploded view: separate the engine sections",
                synonyms=("exploded view", "open up", "separate", "expand", "take apart view")),
    CommandSpec("assemble", needs_target=False, description="put the sections back together (normal view)",
                synonyms=("collapse", "put back together", "back together", "close up", "normal view",
                          "reassemble")),
    CommandSpec("next_step", needs_target=False, description="go to the next step of the repair procedure",
                synonyms=("next step", "next", "continue", "move on")),
    CommandSpec("previous_step", needs_target=False, description="go back one step in the procedure",
                synonyms=("previous step", "previous", "step back", "last step", "go back")),
    CommandSpec("complete", needs_target=False, destructive=True, operator_only=True,
                description="sign off the current repair as complete (needs the verified technician)",
                synonyms=("sign off", "mark complete", "job done", "complete the repair", "finish repair")),
    CommandSpec("undo", needs_target=False, description="undo the last action",
                synonyms=("undo that", "revert", "oops", "take that back")),
    CommandSpec("reset", needs_target=False, destructive=True, operator_only=True,
                description="reset the whole work order and engine (destructive)",
                synonyms=("start over", "reset everything", "reset the engine", "clear all")),
]

GESTURE_TO_COMMAND = {"swipe_down": "remove", "peace": "mark", "loop": "inspect", "swipe_left": "undo",
                      "fist": "reset"}
# Pinch (the trained "pinch_drag" class) is a TAP: it selects the part under the cursor (or the locked
# part), or presses the action chip under the cursor. It used to mean "exploded view", so every pinch
# a user made to pick something exploded the engine (11 Dec). Exploded view: voice or the view buttons.
TAP_GESTURE = "pinch_drag"
TARGET_COMMANDS = {"inspect", "remove", "replace", "tighten", "mark"}


@dataclass
class Part:
    id: str
    name: str
    group: str
    part_number: str
    aliases: Tuple[str, ...] = ()
    layout: Dict[str, float] = field(default_factory=dict)   # front-end geometry hints
    removable: bool = True
    sensor: Optional[str] = None                             # "temperature" | "vibration"


def _parts() -> List[Part]:
    p: List[Part] = [
        Part("spinner", "Spinner", "fan", "TF1-SP-100", ("nose cone", "nose", "cone"), {"z": 0.0}),
        Part("inlet_cowl", "Inlet cowl", "nacelle", "TF1-NC-110", ("intake", "cowl", "nacelle"), {"z": 0.2}, False),
        Part("fan_case", "Fan case", "fan", "TF1-FC-120", ("case", "fan housing"), {"z": 0.5}, False),
    ]
    for i in range(1, N_BLADES + 1):
        p.append(Part(f"blade_{i}", f"Fan blade {i}", "fan", f"TF1-FB-{700 + i}", (f"blade {i}",),
                      {"angle": 360.0 * (i - 1) / N_BLADES, "z": 0.35}))
    for i in range(1, N_BOLTS + 1):
        p.append(Part(f"bolt_{i}", f"Fan case bolt {i}", "fan", f"TF1-BT-{300 + i}", (f"bolt {i}",),
                      {"angle": 360.0 * (i - 1) / N_BOLTS + 15, "z": 0.62}))
    for name, pid, z in (("Booster compressor", "booster", 0.9), ("HP compressor stage 1", "hpc_1", 1.15),
                         ("HP compressor stage 2", "hpc_2", 1.3), ("HP compressor stage 3", "hpc_3", 1.45),
                         ("Combustor", "combustor", 1.75), ("HP turbine", "hpt", 2.05),
                         ("LP turbine", "lpt", 2.3), ("Exhaust cone", "exhaust", 2.65)):
        short = name.lower().replace("stage ", "")
        spoken = short.replace("hp ", "high pressure ").replace("lp ", "low pressure ")   # how people say it
        p.append(Part(pid, name, "core", f"TF1-{pid.upper()[:3]}-{500 + int(z * 100)}",
                      tuple(dict.fromkeys(w for w in (short, spoken) if w != name.lower())), {"z": z},
                      pid not in ("combustor",)))
    for i in range(1, N_EGT + 1):
        p.append(Part(f"egt_{i}", f"EGT probe {i}", "sensors", f"TF1-EG-{40 + i}",
                      (f"temperature probe {i}", f"temperature sensor {i}", f"probe {i}", f"sensor {i}"),
                      {"angle": 90.0 * (i - 1) + 45, "z": 2.2}, True, "temperature"))
    for i in range(1, 3):
        p.append(Part(f"vib_{i}", f"Vibration sensor {i}", "sensors", f"TF1-VB-{60 + i}",
                      (f"vibration probe {i}", f"accelerometer {i}"), {"angle": 180.0 * (i - 1) + 10, "z": 0.75},
                      True, "vibration"))
    for i in range(1, N_CONNECTORS + 1):
        p.append(Part(f"conn_{i}", f"Harness connector {i}", "harness", f"TF1-HC-{80 + i}",
                      (f"connector {i}", f"plug {i}"), {"angle": 60.0 * (i - 1), "z": 1.6}))
    return p


@dataclass
class Tool:
    id: str
    name: str
    kind: str                     # tool | ppe | spare | consumable
    spec: str
    location: str                 # tool-crib bin
    qty: int = 1
    calibrated: str = ""          # calibration due date (calibrated tools only)


# Fictional tool crib for the demo. Each procedure step lists the tool ids it needs.
TOOLS: List[Tool] = [
    Tool("borescope", "Video borescope", "tool", "6 mm probe, 360° tip articulation", "A-01"),
    Tool("ir_thermometer", "IR thermometer", "tool", "-50 to 900 °C", "A-02"),
    Tool("multimeter", "Digital multimeter", "tool", "Thermocouple mode, type K", "A-03", calibrated="2027-03"),
    Tool("fan_lock", "Fan rotor lock", "tool", "TF1-T-110", "B-01"),
    Tool("blade_extractor", "Fan blade extractor", "tool", "TF1-T-210", "B-02"),
    Tool("torque_wrench", "Torque wrench 5-60 Nm", "tool", "±2 %, 3/8 in drive", "B-03", calibrated="2027-01"),
    Tool("socket_set", "Socket set 8-19 mm", "tool", "6-point, 3/8 in drive", "B-04"),
    Tool("probe_socket", "EGT probe socket", "tool", "TF1-T-340", "B-05"),
    Tool("gloves", "Cut-resistant gloves", "ppe", "Cut level F", "C-01", qty=4),
    Tool("safety_glasses", "Safety glasses", "ppe", "Impact rated", "C-02", qty=6),
    Tool("torque_seal", "Torque seal marker", "consumable", "Orange", "D-01", qty=3),
    Tool("anti_seize", "High-temperature anti-seize", "consumable", "Nickel, 1100 °C", "D-02"),
    Tool("spare_blade", "Fan blade (spare)", "spare", "P/N TF1-FB-707", "S-01", qty=2),
    Tool("spare_probe", "EGT probe (spare)", "spare", "P/N TF1-EG-42", "S-02", qty=3),
]
TOOL_IDS = {t.id for t in TOOLS}


@dataclass
class Fault:
    part: str
    title: str
    severity: str                 # "high" | "medium" | "low"
    finding: str
    procedure: List[Dict[str, object]]   # steps: {"text", "command", "part", "spec"?, "warning"?, "tools"}
    task_card: str = ""                  # fictional task-card number shown in the manual panel


def _faults() -> List[Fault]:
    return [
        Fault("blade_7", "Cracked fan blade", "high",
              "Borescope: ~4 mm crack near the root of fan blade 7.",
              [{"text": "Inspect fan blade 7 and confirm the crack", "command": "inspect", "part": "blade_7",
                "tools": ["borescope", "safety_glasses"]},
               {"text": "Remove fan blade 7", "command": "remove", "part": "blade_7",
                "warning": "Fan must be locked. Wear cut-resistant gloves.",
                "tools": ["fan_lock", "blade_extractor", "gloves"]},
               {"text": "Install new fan blade (P/N TF1-FB-707)", "command": "replace", "part": "blade_7",
                "tools": ["spare_blade", "gloves"]},
               {"text": "Torque blade retainer", "command": "tighten", "part": "blade_7", "spec": "25 Nm",
                "tools": ["torque_wrench", "socket_set"]},
               {"text": "Sign off the repair", "command": "complete", "part": "blade_7", "tools": []}],
              "TC 72-21-07"),
        Fault("bolt_4", "Loose fan case bolt", "medium",
              "Torque check: fan case bolt 4 below spec, torque stripe broken.",
              [{"text": "Inspect fan case bolt 4", "command": "inspect", "part": "bolt_4",
                "tools": ["safety_glasses"]},
               {"text": "Tighten fan case bolt 4", "command": "tighten", "part": "bolt_4", "spec": "32 Nm",
                "tools": ["torque_wrench", "socket_set"]},
               {"text": "Mark the new torque stripe", "command": "mark", "part": "bolt_4",
                "tools": ["torque_seal"]},
               {"text": "Sign off the repair", "command": "complete", "part": "bolt_4", "tools": []}],
              "TC 72-23-04"),
        Fault("egt_2", "EGT probe reading high", "high",
              "EGT probe 2 reads ~85 °C above the other probes.",
              [{"text": "Inspect EGT probe 2 readings", "command": "inspect", "part": "egt_2",
                "tools": ["multimeter"]},
               {"text": "Remove EGT probe 2", "command": "remove", "part": "egt_2",
                "warning": "Let the engine cool below 50 °C first.",
                "tools": ["ir_thermometer", "probe_socket", "gloves"]},
               {"text": "Install new EGT probe (P/N TF1-EG-42)", "command": "replace", "part": "egt_2",
                "tools": ["spare_probe", "anti_seize"]},
               {"text": "Torque probe to spec", "command": "tighten", "part": "egt_2", "spec": "18 Nm",
                "tools": ["torque_wrench", "probe_socket"]},
               {"text": "Sign off the repair", "command": "complete", "part": "egt_2", "tools": []}],
              "TC 77-21-02"),
    ]


PARTS = {p.id: p for p in _parts()}


def catalog() -> Dict[str, object]:
    return {"engine": {"model": "TF-1 demo turbofan", "serial": "TF1-DEMO-0042",
                       "note": "Fictional engine and data, for demonstration only."},
            "parts": [asdict(p) for p in PARTS.values()],
            "commands": [{"name": c.name, "needs_target": c.needs_target, "destructive": c.destructive,
                          "operator_only": c.operator_only, "description": c.description,
                          "synonyms": list(c.synonyms)} for c in COMMANDS],
            "gesture_to_command": GESTURE_TO_COMMAND,
            "tools": [asdict(t) for t in TOOLS]}


# Whisper context prompt: a few natural sentences that use the scene's words. Measured on 20 held-out
# phrases in noise (10 Dec): 0% word errors vs 2.5% with a plain word list as hotwords (which made it
# much worse on quiet speech: 47-107% WER), at the same ~190 ms. Keep it sentence-like and short.
ASR_PROMPT = ("Hey Nova, inspect fan blade 7 on the TF-1 engine. Remove EGT probe 3 and check vibration sensor 2. "
              "Tighten fan case bolt 4, then tighten connector 2. Go to EGT probe 2. Mark this. Replace the HP turbine, the LP turbine and the combustor. "
              "Show me the booster compressor, harness connector 5, the spinner, the inlet cowl and the exhaust cone. "
              "Next step. Undo.")


def asr_prompt(assistant_name: str = "Nova") -> str:
    return ASR_PROMPT.replace("Nova", assistant_name.strip().title() or "Nova")


def vocabulary() -> List[str]:
    words = set()
    for c in COMMANDS:
        for s in (c.name.replace("_", " "),) + c.synonyms:
            words.update(s.split())
    for p in PARTS.values():
        for s in (p.name,) + p.aliases:
            words.update(w for w in s.lower().split() if not w.isdigit())
    words.update(["this", "that", "it", "here", "there", "the", "a", "yes", "no", "confirm", "cancel",
                  "first", "second", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
                  "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
                  "eighteen", "please", "what", "is", "wrong", "with", "left"])
    return sorted(w.lower() for w in words)


class SensorSim:
    """Plausible live readings (fictional). EGT probe 2 runs hot until replaced."""

    def __init__(self, seed: int = 7) -> None:
        self.rng = random.Random(seed)
        self.t0 = time.time()

    def read(self, part_id: str, status: str) -> Optional[Dict[str, float]]:
        p = PARTS.get(part_id)
        if not p or not p.sensor:
            return None
        t = time.time() - self.t0
        if p.sensor == "temperature":
            base = 612.0 + 6 * math.sin(t / 7 + hash(part_id) % 5)
            if part_id == "egt_2" and status not in ("replaced",):
                base += 85.0
            return {"value": round(base + self.rng.gauss(0, 1.5), 1), "unit": "°C", "limit": 650.0}
        base = 0.42 + 0.05 * math.sin(t / 3)
        return {"value": round(base + self.rng.gauss(0, 0.01), 3), "unit": "in/s", "limit": 1.0}


@dataclass
class Action:
    t: str
    command: str
    part: Optional[str]
    user: str
    message: str
    before: Dict[str, object]


class WorkOrder:
    """Live state of the repair job: part statuses, procedure steps, notes, sign-offs, history."""

    def __init__(self) -> None:
        self.sensors = SensorSim()
        self.reset_state()

    def reset_state(self) -> None:
        self.id = "WO-" + time.strftime("%Y%m%d-%H%M")
        self.status: Dict[str, str] = {pid: "ok" for pid in PARTS}
        self.faults = _faults()
        for f in self.faults:
            self.status[f.part] = "faulty"
        self.step: Dict[str, int] = {f.part: 0 for f in self.faults}
        self.active_fault: str = self.faults[0].part
        self.exploded = False
        self.notes: List[Dict[str, str]] = []
        self.signoffs: List[Dict[str, str]] = []
        self.history: List[Action] = []
        self.selected: Optional[str] = None
        self.started = time.strftime("%Y-%m-%d %H:%M:%S")

    # ------------------------------------------------------------------ helpers
    def _snapshot(self) -> Dict[str, object]:
        return copy.deepcopy({"status": self.status, "step": self.step, "active": self.active_fault,
                              "exploded": self.exploded, "notes": self.notes, "signoffs": self.signoffs,
                              "selected": self.selected})

    def _restore(self, s: Dict[str, object]) -> None:
        self.status, self.step = s["status"], s["step"]          # type: ignore[assignment]
        self.active_fault, self.exploded = s["active"], s["exploded"]  # type: ignore[assignment]
        self.notes, self.signoffs, self.selected = s["notes"], s["signoffs"], s["selected"]  # type: ignore[assignment]

    def fault(self, part: str) -> Optional[Fault]:
        return next((f for f in self.faults if f.part == part), None)

    def current_step(self, part: Optional[str] = None) -> Optional[Dict[str, str]]:
        f = self.fault(part or self.active_fault)
        if f is None:
            return None
        i = self.step[f.part]
        return f.procedure[i] if i < len(f.procedure) else None

    def context_text(self) -> str:
        lines = [f"Work order {self.id} on TF-1 demo engine (fictional data)."]
        for f in self.faults:
            i = self.step[f.part]
            state = ("all steps done" if i >= len(f.procedure)
                     else f"now at step {i + 1}/{len(f.procedure)}: {f.procedure[i]['text']}")
            done = "; ".join(st["text"] for st in f.procedure[:i])
            lines.append(f"- {PARTS[f.part].name}: {f.title} ({f.severity}). Original finding: {f.finding} "
                         f"Steps already DONE: {done or 'none yet'}. Status: {state}. "
                         f"Part status: {self.status.get(f.part, 'ok')}.")
        if self.selected:
            lines.append(f"Currently selected: {PARTS[self.selected].name}.")
        step = self.current_step()
        if step:
            lines.append(f"Next step: {step['text']}" + (f" (spec {step['spec']})" if step.get("spec") else ""))
        return "\n".join(lines)

    # ------------------------------------------------------------------ actions
    def execute(self, command: str, part: Optional[str], user: str = "unknown") -> Tuple[bool, str]:
        before = self._snapshot()
        ok, msg = self._apply(command, part, user)
        if ok and command not in ("undo",):
            self.history.append(Action(time.strftime("%H:%M:%S"), command, part, user, msg, before))
        return ok, msg

    def _advance(self, command: str, part: Optional[str]) -> str:
        target = part or self.active_fault
        f = self.fault(target)
        if f is None:
            return ""
        step = self.current_step(f.part)
        if step and step["command"] == command and step["part"] == target:
            self.step[f.part] += 1
            self.active_fault = f.part
            nxt = self.current_step(f.part)
            return f" Step done. Next: {nxt['text']}." if nxt else " All steps done."
        return ""

    def _apply(self, command: str, part: Optional[str], user: str) -> Tuple[bool, str]:
        name = PARTS[part].name if part in PARTS else ""
        if command in TARGET_COMMANDS and part not in PARTS:
            return False, "Which part?"
        if command == "inspect":
            self.selected = part
            if self.status[part] == "ok":
                self.status[part] = "inspected" if self.fault(part) is None else self.status[part]
            f = self.fault(part)
            info = f" Finding: {f.finding}" if f else " No findings."
            return True, f"Inspecting {name}.{info}{self._advance(command, part)}"
        if command == "remove":
            if not PARTS[part].removable:
                return False, f"{name} cannot be removed in this procedure."
            self.status[part] = "removed"
            return True, f"{name} removed.{self._advance(command, part)}"
        if command == "replace":
            self.status[part] = "replaced"
            return True, f"New {name} installed.{self._advance(command, part)}"
        if command == "tighten":
            step = self.current_step(part)
            spec = f" to {step['spec']}" if step and step.get("spec") else ""
            if self.status[part] in ("faulty",):
                self.status[part] = "serviced"
            return True, f"{name} torqued{spec}.{self._advance(command, part)}"
        if command == "mark":
            self.status[part] = "marked" if self.status[part] in ("ok", "inspected") else self.status[part]
            self.notes.append({"t": time.strftime("%H:%M:%S"), "part": part, "user": user, "text": "Flagged as finding"})
            return True, f"{name} flagged.{self._advance(command, part)}"
        if command == "explode":
            self.exploded = True
            return True, "Exploded view."
        if command == "assemble":
            self.exploded = False
            return True, "Normal view."
        if command in ("next_step", "previous_step"):
            f = self.fault(self.active_fault)
            if f is None:
                return False, "No active repair."
            i = self.step[f.part] + (1 if command == "next_step" else -1)
            self.step[f.part] = max(0, min(i, len(f.procedure)))
            step = self.current_step()
            return True, f"Step {self.step[f.part] + 1}: {step['text']}" if step else "Procedure finished."
        if command == "complete":
            f = self.fault(self.active_fault)
            if f is None:
                return False, "No active repair."
            step = self.current_step(f.part)
            if step is None or step["command"] != "complete":
                return False, "Finish the remaining steps before sign-off."
            self.step[f.part] += 1
            self.status[f.part] = "signed_off"
            self.signoffs.append({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "part": f.part, "user": user,
                                  "fault": f.title})
            nxt = next((x.part for x in self.faults if self.step[x.part] < len(x.procedure)), None)
            if nxt:
                self.active_fault = nxt
            return True, f"{PARTS[f.part].name} repair signed off by {user}."
        if command == "undo":
            if not self.history:
                return False, "Nothing to undo."
            last = self.history.pop()
            self._restore(last.before)
            return True, f"Undone: {last.command}" + (f" on {PARTS[last.part].name}" if last.part in PARTS else "")
        if command == "reset":
            self.reset_state()
            return True, "Work order reset."
        return False, f"Unknown command {command}."

    def add_note(self, part: Optional[str], text: str, user: str) -> None:
        self.notes.append({"t": time.strftime("%H:%M:%S"), "part": part or "", "user": user, "text": text})

    # ------------------------------------------------------------------ saved job (survives a restart)
    SAVE_VERSION = 1

    def to_json(self) -> Dict[str, object]:
        return {"version": self.SAVE_VERSION, "id": self.id, "started": self.started, **self._snapshot(),
                "history": [asdict(a) for a in self.history]}

    def from_json(self, d: Dict[str, object]) -> bool:
        """Restore a saved job. False (and nothing changed) if it doesn't fit this scenario."""
        try:
            if d.get("version") != self.SAVE_VERSION:
                return False
            status = dict(d["status"])                                   # type: ignore[arg-type]
            step = {k: int(v) for k, v in dict(d["step"]).items()}       # type: ignore[arg-type]
            if set(status) != set(PARTS) or set(step) != {f.part for f in self.faults}:
                return False
            history = [Action(**a) for a in d.get("history", [])]       # type: ignore[union-attr]
            self._restore({"status": status, "step": step, "active": d["active"], "exploded": bool(d["exploded"]),
                           "notes": list(d["notes"]), "signoffs": list(d["signoffs"]),  # type: ignore[arg-type]
                           "selected": d.get("selected")})
            self.id, self.started, self.history = str(d["id"]), str(d["started"]), history
            return True
        except Exception:  # noqa: BLE001 - a damaged file means a fresh job, never a crash
            return False

    def state(self) -> Dict[str, object]:
        faults = []
        for f in self.faults:
            i = self.step[f.part]
            faults.append({"part": f.part, "name": PARTS[f.part].name, "title": f.title, "severity": f.severity,
                           "finding": f.finding, "step": i, "steps": f.procedure, "done": i >= len(f.procedure),
                           "task_card": f.task_card})
        sensors = {pid: self.sensors.read(pid, self.status[pid]) for pid, p in PARTS.items() if p.sensor}
        return {"id": self.id, "status": self.status, "faults": faults, "active": self.active_fault,
                "current_step": self.current_step(), "exploded": self.exploded, "notes": self.notes,
                "signoffs": self.signoffs, "selected": self.selected, "sensors": sensors,
                "history": [{"t": a.t, "command": a.command, "part": a.part, "user": a.user, "message": a.message}
                            for a in self.history[-20:]]}

    def report(self) -> Dict[str, object]:
        st = self.state()
        return {"title": f"Maintenance report {self.id}", "engine": catalog()["engine"], "started": self.started,
                "generated": time.strftime("%Y-%m-%d %H:%M:%S"), "faults": st["faults"], "notes": self.notes,
                "signoffs": self.signoffs, "actions": [asdict(a) | {"before": None} for a in self.history],
                "disclaimer": "Fictional engine and data, generated by a research prototype."}
