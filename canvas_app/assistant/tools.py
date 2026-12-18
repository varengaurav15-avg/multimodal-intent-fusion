"""The assistant's tools: what Nova can DO as an agent (12 Dec).

Kept small on purpose: a 4B local model picks reliably from a few clear tools, not from twenty.
Every action tool goes through the runtime (server/runtime.py: Runtime._agent_action), which applies
the same rules as voice and gestures: risky or irreversible steps ask the user to confirm, sign-off
and reset need the verified technician. The model gets a short text result back ("Done: ...",
"Waiting: ...", "Failed: ...") and words its answer from it.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Sequence

PART_ID_HINT = ("Part ids: spinner, inlet_cowl, fan_case, blade_1..blade_18 (fan blades), bolt_1..bolt_12 "
                "(fan case bolts), booster, hpc_1..hpc_3 (HP compressor stages), combustor, hpt (HP turbine), "
                "lpt (LP turbine), exhaust (exhaust cone), egt_1..egt_4 (EGT probes), vib_1..vib_2 "
                "(vibration sensors), conn_1..conn_6 (harness connectors).")


def tool_specs(commands: Sequence[Any], part_ids: Sequence[str]) -> List[Dict[str, Any]]:
    """Ollama / OpenAI-style function specs. `commands` are fusion.types.CommandSpec."""
    cmd_lines = "; ".join(f"{c.name}: {c.description}" for c in commands)
    parts = list(part_ids)
    return [
        {"type": "function", "function": {
            "name": "do_action",
            "description": ("Carry out ONE action in the maintenance app, exactly as if the user had said it. "
                            "Call it again for each further action. Actions: " + cmd_lines + "."),
            "parameters": {"type": "object", "properties": {
                "command": {"type": "string", "enum": [c.name for c in commands]},
                "part": {"type": "string", "enum": parts + [""],
                         "description": "The part, or empty for actions without a part, or when the user "
                                        "says this/that/it (the part they point at is used). " + PART_ID_HINT}},
                "required": ["command"]}}},
        {"type": "function", "function": {
            "name": "do_step",
            "description": ("Do the CURRENT repair step of a fault (its own action: inspect, remove, replace, "
                            "tighten, mark or sign off). To fix a fault, call this again and again, one step each, "
                            "until a result says Waiting, Failed or all steps done. Faults: blade_7 (cracked fan "
                            "blade), bolt_4 (loose fan case bolt), egt_2 (EGT probe reading hot)."),
            "parameters": {"type": "object", "properties": {
                "fault": {"type": "string", "enum": ["blade_7", "bolt_4", "egt_2", ""],
                          "description": "the faulty part; empty = the fault being worked on"}},
                "required": []}}},
        {"type": "function", "function": {
            "name": "part_info",
            "description": "Look up a part: name, part number, status, live sensor reading and any fault "
                           "with its repair steps. Use it when asked about a part not in the facts.",
            "parameters": {"type": "object", "properties": {
                "part": {"type": "string", "description": "part id, the same ids as do_action (blade_9, bolt_4, egt_2...)"}},
                "required": ["part"]}}},
        {"type": "function", "function": {
            "name": "add_note",
            "description": "Write a note into the job report (for example a finding the user dictates).",
            "parameters": {"type": "object", "properties": {
                "text": {"type": "string"},
                "part": {"type": "string", "description": "part id it is about (same ids as do_action), or empty"}},
                "required": ["text"]}}},
        {"type": "function", "function": {
            "name": "verify_identity",
            "description": ("Start the face check that makes the signed-in technician verified (needed for sign-off "
                            "and reset): the user blinks slowly, then turns their head to one side and back. Use it "
                            "when they ask to be verified, ask how to sign off, or a sign-off was just refused."),
            "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {
            "name": "set_view",
            "description": "Change the 3-D view: xray_on (see through the casing), xray_off, home (reset the "
                           "camera to the start view), zoom_in, zoom_out, turn_left, turn_right (turn the engine "
                           "45 degrees), turn_around (show the back). For the exploded view use do_action explode.",
            "parameters": {"type": "object", "properties": {
                "view": {"type": "string", "enum": list(VIEWS)}},
                "required": ["view"]}}},
        {"type": "function", "function": {
            "name": "set_reminder",
            "description": ("Remind the user of something later ('remind me in 10 minutes to re-check the torque', "
                            "'set a 5 minute timer'). You say the text aloud when the time is up. Do NOT do the "
                            "action itself now."),
            "parameters": {"type": "object", "properties": {
                "minutes": {"type": "number", "description": "how long from now, in minutes (30 seconds = 0.5)"},
                "text": {"type": "string", "description": "what to remind them of, short, e.g. re-check the "
                                                          "torque on fan case bolt 4; empty for a plain timer"}},
                "required": ["minutes"]}}},
        {"type": "function", "function": {
            "name": "cancel_reminders",
            "description": "Cancel reminders or timers the user asks to cancel.",
            "parameters": {"type": "object", "properties": {
                "about": {"type": "string", "description": "which one: 'timer' for timers, a few words of the "
                                                           "reminder (e.g. shift lead), or empty for ALL"}},
                "required": []}}},
    ]


# only offered to the model when the user's words ask to cancel (live, 13 Dec: it cancelled every reminder
# right after setting a new one, and said so even when the runtime refused)
CANCEL_RE = re.compile(r"\b(cancel|stop|clear|delete|remove|forget|turn off|switch off|scrap|drop|never ?mind|"
                       r"no more)\b", re.I)
# set_view: name -> (the `view` event's fields, what the model is told)
VIEWS: Dict[str, Any] = {
    "xray_on": ({"xray": True}, "X-ray view on."), "xray_off": ({"xray": False}, "X-ray view off."),
    "home": ({"home": True}, "view reset."),
    "zoom_in": ({"zoom": 1}, "zoomed in."), "zoom_out": ({"zoom": -1}, "zoomed out."),
    "turn_left": ({"rotate": 45}, "engine turned left."), "turn_right": ({"rotate": -45}, "engine turned right."),
    "turn_around": ({"rotate": 180}, "showing the back of the engine."),
}
REMINDER_MAX = 5                         # at most this many at once
REMINDER_MAX_MIN = 240.0                 # up to 4 hours ahead


def duration_text(minutes: float) -> str:
    """0.5 -> '30 seconds', 1 -> '1 minute', 90 -> '1 hour 30 minutes'."""
    secs = int(round(minutes * 60))
    if secs < 60:
        return f"{secs} second{'' if secs == 1 else 's'}"
    h, m = divmod(int(round(secs / 60)), 60)
    out = ([f"{h} hour{'' if h == 1 else 's'}"] if h else []) + ([f"{m} minute{'' if m == 1 else 's'}"] if m else [])
    return " ".join(out)


def reminder_text(text: Any) -> str:
    """The model's reminder text, tidied for speech: one line, no leading 'to', at most 160 characters.
    Empty for a plain timer: the model wrote "set a 30 second timer" or "timer" (live, 13 Dec)."""
    t = " ".join(str(text or "").split())[:160].strip(" .")
    t = re.sub(r"^(?:to|that|about)\s+", "", t, flags=re.I)
    if re.fullmatch(r"(?:(?:set|start)\s+)?(?:an?\s+|the\s+|my\s+)?(?:[\w.-]+\s+){0,3}(?:timer|alarm|countdown)"
                    r"(?:\s+(?:for|of)\s+[\w.\s-]+)?|timer|alarm|reminder|", t, flags=re.I):
        return ""
    return t


def pick_reminders(items: Sequence[Any], about: Any) -> List[int]:
    """Indexes of the reminders (due, what, spoken) that 'about' names: 'timer' = the plain timers, words =
    the reminder(s) sharing the most words of 4+ letters or numbers, empty / 'all' = every one."""
    a = " ".join(str(about or "").lower().split())
    if a in ("", "all", "every", "everything", "all of them", "reminders", "all reminders"):
        return list(range(len(items)))
    if re.search(r"\btimers?\b", a):
        return [i for i, it in enumerate(items) if not it[1]]
    words = {w for w in re.findall(r"[a-z0-9]+", a) if len(w) >= 4 or w.isdigit()} - {"reminder", "reminders", "about"}
    score = [len(words & set(re.findall(r"[a-z0-9]+", it[1].lower()))) for it in items]
    best = max(score, default=0)
    return [i for i, s in enumerate(score) if s and s == best]


def due_text(minutes: float, what: str) -> str:
    """What Nova says when it is due."""
    if not what:
        unit = re.sub(r"(second|minute|hour)s\b", r"\1", duration_text(minutes))
        return f"Your {unit} timer is done."
    return f"Reminder: {what[:1].upper() + what[1:]}."


def part_info_text(pid: str, parts: Mapping[str, Any], state: Mapping[str, Any]) -> str:
    """One paragraph about a part from the live work order state (WorkOrder.state())."""
    p = parts.get(pid)
    if p is None:
        return f"Failed: unknown part {pid}."
    out = [f"{p.name}: part number {p.part_number}, status {state['status'].get(pid, 'ok')}."]
    r: Optional[Mapping[str, Any]] = state.get("sensors", {}).get(pid)
    if r:
        over = r["value"] > r["limit"]
        out.append(f"Sensor {r['value']} {r['unit']} (limit {r['limit']:g}){' OVER LIMIT' if over else ''}.")
    for f in state.get("faults", []):
        if f["part"] == pid:
            done = f.get("step", 0)
            steps = f.get("steps", [])
            out.append(f"Fault: {f.get('title', '')}. Finding: {f.get('finding', '')}.")
            if steps:
                out.append("Steps: " + "; ".join(
                    ("DONE " if i < done else "") + s["text"] + (f" ({s['spec']})" if s.get("spec") else "")
                    for i, s in enumerate(steps)) + ".")
    if len(out) == 1 and state['status'].get(pid, "ok") == "ok":
        out.append("No faults on it.")
    return " ".join(out)
