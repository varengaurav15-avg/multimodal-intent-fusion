"""Nova's long-term memory: short facts people ask it to keep ("remember that bolt 4 was re-torqued on
Monday", "my name is pronounced Vah-run", "I'm based in Bengaluru").

Per signed-in person, kept across days in data/learned/memory.json (atomic writes). A guest's memories last
only for that visit: the next guest at a demo is a different person. Facts are shown to the model in its live
facts; it adds them with the `remember` tool and removes them with `forget_memory`.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

MAX_PER_USER = 40
MAX_CHARS = 200
SHARED = "_shared"                    # facts about the workshop / job, for everyone
# forget_memory is only offered when the user's own words ask to forget (as cancel_reminders)
FORGET_RE = re.compile(r"\b(forget|delete|erase|remove|clear|wipe|don't remember|do not remember)\b", re.I)


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", " ".join(str(text).lower().split()))


class NovaMemory:
    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else None          # None = nothing written (tests, --no-learning)
        self._lock = threading.Lock()
        self._data: Dict[str, List[Dict[str, str]]] = {}
        self._guest: List[Dict[str, str]] = []
        if self.path and self.path.is_file():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                self._data = {str(k): [dict(x) for x in v if isinstance(x, dict) and x.get("text")]
                              for k, v in (raw.get("users") or {}).items() if isinstance(v, list)}
            except (OSError, ValueError, AttributeError):
                self._data = {}                             # damaged file: start empty, never crash

    def _save(self) -> None:
        if not self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"users": self._data}, indent=1, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            pass                                           # memory is a convenience: never break the app

    def _bucket(self, user: str) -> List[Dict[str, str]]:
        if user in ("", "guest"):
            return self._guest
        return self._data.setdefault(user, [])

    def remember(self, user: str, text: str, shared: bool = False) -> str:
        text = " ".join(str(text or "").split())[:MAX_CHARS].strip()
        if len(text) < 3:
            return "Failed: nothing to remember."
        with self._lock:
            items = self._bucket(SHARED if shared else user)
            key = _norm(text)
            items[:] = [x for x in items if _norm(x["text"]) != key]
            items.append({"text": text, "date": time.strftime("%Y-%m-%d")})
            del items[:-MAX_PER_USER]                      # oldest dropped first
            if not (user in ("", "guest") and not shared):
                self._save()
        where = " (for everyone)" if shared else (" for this visit" if user in ("", "guest") else "")
        return f"Done: remembered{where}: {text}"

    def forget(self, user: str, about: str) -> str:
        words = [w for w in _norm(about).split() if len(w) > 2]
        with self._lock:
            gone = 0
            for bucket in (self._bucket(user), self._data.get(SHARED, [])):
                keep = [x for x in bucket if not words or not all(w in _norm(x["text"]) for w in words)]
                gone += len(bucket) - len(keep)
                bucket[:] = keep
            self._save()
        return f"Done: forgot {gone} thing(s)." if gone else "Failed: nothing remembered matches that."

    def new_guest(self) -> None:
        with self._lock:
            self._guest = []

    def facts(self, user: str, name: str = "") -> str:
        with self._lock:
            own = list(self._bucket(user))
            shared = list(self._data.get(SHARED, []))
        lines = []
        if own:
            who = name or "this user"
            lines.append(f"You remember about {who}: " + "; ".join(f"{x['text']} ({x['date']})" for x in own) + ".")
        if shared:
            lines.append("You remember about the workshop: " + "; ".join(f"{x['text']} ({x['date']})" for x in shared) + ".")
        return "\n".join(lines)


def memory_tool_specs() -> List[Dict]:
    return [
        {"type": "function", "function": {
            "name": "remember",
            "description": ("Keep a short fact for later days: when the user says 'remember ...', tells you something "
                            "about themselves (name, city, preferences) or about the workshop or engine history."),
            "parameters": {"type": "object", "properties": {
                "text": {"type": "string", "description": "ONE fact, short, in third person, e.g. 'lives in Bengaluru'; "
                                                          "call remember again for each further fact"},
                "shared": {"type": "boolean", "description": "true for facts about the workshop or engine (for everyone)"}},
                "required": ["text"]}}},
        {"type": "function", "function": {
            "name": "forget_memory",
            "description": "Forget something remembered, only when the user asks you to forget it.",
            "parameters": {"type": "object", "properties": {
                "about": {"type": "string", "description": "a few words of what to forget"}},
                "required": ["about"]}}},
    ]
