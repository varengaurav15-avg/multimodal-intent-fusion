"""Open conversation with the assistant: any question, grounded in the live job.

The local LLM gets the live facts (work order, current step, sensor readings, recent actions,
who is signed in, what the user is pointing at) and the last few turns of the conversation.
Rules in the prompt: short spoken answers; facts about THIS engine only from the facts given
(no invented part numbers, torques or readings); general questions answered briefly; it never
claims to have done something (actions only happen through commands, which the fusion engine
decides). The reply is streamed: every finished sentence is emitted at once so the front end can
start speaking while the rest is still being generated.

Events (type "assistant"): {id, kind: "answer", state: "thinking" | "partial" | "done",
text (so far), sentence (newly finished sentence, speak this), question, source: "llm" | "fallback"}.
"""
from __future__ import annotations

import re
import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

DEFAULT_NAME = "Nova"
MAX_TURNS = 6                  # remembered user+assistant messages
FORGET_AFTER_S = 300.0         # a new conversation after 5 min of silence
MAX_ANSWER_S = 20.0
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

SYSTEM_PROMPT = """You are {name}, the voice assistant built into a hands-free augmented-reality maintenance tool. \
The user works on a TF-1 demo turbofan (a fictional engine; all its data is demo data) using voice, hand \
gestures and head direction. You are talking to {user}.

How to answer:
- Your words are spoken aloud: 1 to 3 short sentences, plain words, no lists, no markdown, no emoji.
- For anything about THIS engine or job, use only the live facts below. If they do not say, say you don't \
know and point to the procedure or the part card. Never invent part numbers, torque values or readings.
- General questions (how jet engines work, safety practice, small talk) are fine: answer briefly from \
general knowledge, and say so when you are not sure.
- Actions only happen when the user gives a command; this conversation cannot carry them out. If the user \
asks you to do something, give them the exact words, for example: Just say "remove fan blade 7". \
Never claim you did something.
- Safety first: mention the warning when it applies.
- What the user can do: inspect, remove, replace, tighten or mark a part (say it, or point and say "this"); \
explode or assemble the view; next or previous step; undo; sign off (verified technician only); \
wave to switch the system on or off; thumbs up or "yes" to confirm. Gestures: swipe down = remove, \
peace = mark, loop = inspect, swipe left = undo, fist = reset, pinch and drag = exploded view.

Live facts:
{facts}"""


class Assistant:
    def __init__(self, llm_fn: Callable[[], Any], facts_fn: Callable[[], str], emit: Callable[..., None],
                 fallback_fn: Callable[[str], str], name: str = DEFAULT_NAME) -> None:
        self.llm_fn, self.facts_fn, self.emit, self.fallback_fn = llm_fn, facts_fn, emit, fallback_fn
        self.name = name
        self.memory: Deque[Dict[str, str]] = deque(maxlen=MAX_TURNS)
        self._last_turn = 0.0
        self._gen = 0                      # bumps on every new question: older answers stop
        self._lock = threading.Lock()
        self._busy_until = 0.0
        self._next_id = 0

    # ------------------------------------------------------------------ state
    @property
    def answering(self) -> bool:
        return time.monotonic() < self._busy_until

    def reset(self) -> None:
        """New user or a long pause: forget the conversation."""
        with self._lock:
            self.memory.clear()
            self._gen += 1
            self._busy_until = 0.0

    def cancel(self) -> None:
        """The user started talking again (barge-in): stop the current answer."""
        with self._lock:
            self._gen += 1
            self._busy_until = 0.0

    # ------------------------------------------------------------------ asking
    def messages(self, question: str, user: str) -> List[Dict[str, str]]:
        sys = SYSTEM_PROMPT.format(name=self.name, user=user, facts=self.facts_fn())
        return [{"role": "system", "content": sys}] + list(self.memory) + [{"role": "user", "content": question}]

    def ask(self, question: str, user: str = "the technician", wait: bool = False) -> int:
        """Answer in the background (wait=True: in this thread, for tests). Returns the answer id."""
        with self._lock:
            if time.monotonic() - self._last_turn > FORGET_AFTER_S:
                self.memory.clear()
            self._gen += 1
            gen = self._gen
            self._next_id += 1
            aid = self._next_id
            self._busy_until = time.monotonic() + MAX_ANSWER_S
        msgs = self.messages(question, user)
        self.emit("assistant", id=aid, kind="answer", state="thinking", text="", sentence="", question=question)
        if wait:
            self._run(aid, gen, question, msgs)
        else:
            threading.Thread(target=self._run, args=(aid, gen, question, msgs), daemon=True,
                             name="assistant").start()
        return aid

    def _run(self, aid: int, gen: int, question: str, msgs: List[Dict[str, str]]) -> None:
        llm = self.llm_fn()
        text, source = "", "llm"
        try:
            if llm is None or not getattr(llm, "ready", False):
                raise RuntimeError("no LLM")
            text = self._stream(aid, gen, question, llm, msgs)
        except Exception:  # noqa: BLE001 - never leave the user without an answer
            if gen != self._gen:
                return
            text, source = self.fallback_fn(question), "fallback"
            self.emit("assistant", id=aid, kind="answer", state="partial", text=text, sentence=text,
                      question=question, source=source)
        if gen != self._gen:
            return                                 # interrupted: a newer question owns the floor
        text = text.strip() or self.fallback_fn(question)
        with self._lock:
            self.memory.append({"role": "user", "content": question})
            self.memory.append({"role": "assistant", "content": text})
            self._last_turn = time.monotonic()
            self._busy_until = 0.0
        self.emit("assistant", id=aid, kind="answer", state="done", text=text, sentence="", question=question,
                  source=source)

    def _stream(self, aid: int, gen: int, question: str, llm: Any, msgs: List[Dict[str, str]]) -> str:
        t0 = time.monotonic()
        buf, emitted = "", 0                       # emitted = sentences already sent for speaking
        it = llm.stream(msgs)
        try:
            for piece in it:
                if gen != self._gen:
                    break                          # stop generating: closes the stream
                buf += piece
                parts = _SENTENCE_END.split(buf)   # all but the last part are finished sentences
                for sentence in parts[emitted:len(parts) - 1]:
                    self.emit("assistant", id=aid, kind="answer", state="partial", text=_clean(buf),
                              sentence=_clean(sentence), question=question, source="llm")
                emitted = max(emitted, len(parts) - 1)
                if time.monotonic() - t0 > MAX_ANSWER_S:
                    break
        finally:
            close = getattr(it, "close", None)
            if close:
                close()
        if not buf.strip():
            raise TimeoutError("no answer")
        parts = _SENTENCE_END.split(buf)
        tail = " ".join(parts[emitted:]).strip()
        if tail and gen == self._gen:
            self.emit("assistant", id=aid, kind="answer", state="partial", text=_clean(buf), sentence=_clean(tail),
                      question=question, source="llm")
        return _clean(buf)


def _clean(text: str) -> str:
    """Spoken text: no markdown symbols the TTS would read out."""
    return re.sub(r"[*_#`]+", "", text).strip()


def is_addressed(text: str, name: str = DEFAULT_NAME) -> bool:
    return re.search(rf"\b{re.escape(name.lower())}\b", text.lower()) is not None


QUIET_PHRASES = ("be quiet", "stop suggestions", "stop suggesting", "stop talking", "quiet please",
                 "no more suggestions", "shut up", "mute suggestions", "stop the suggestions")
UNQUIET_PHRASES = ("you can talk again", "suggestions on", "resume suggestions", "start suggestions",
                   "turn suggestions on", "unmute")


def quiet_request(text: str) -> Optional[bool]:
    """True = 'be quiet' (no suggestions), False = 'you can talk again', None = neither."""
    t = " ".join(re.findall(r"[a-z']+", text.lower()))
    if any(p in t for p in UNQUIET_PHRASES):
        return False
    if any(p in t for p in QUIET_PHRASES):
        return True
    return None


def facts_text(work_context: str, sensors: Dict[str, Optional[Dict[str, float]]], part_names: Dict[str, str],
               history: List[Dict[str, Any]], user: Tuple[str, str], focus: Optional[str]) -> str:
    """The live facts block for the prompt."""
    lines = [work_context]
    over, normal = [], []
    for pid, r in sensors.items():
        if not r:
            continue
        s = f"{part_names.get(pid, pid)} {r['value']} {r['unit']} (limit {r['limit']:g})"
        (over if r["value"] > r["limit"] else normal).append(s)
    if over:
        lines.append("Sensors OVER LIMIT: " + "; ".join(over) + ".")
    if normal:
        lines.append("Sensors within limits: " + "; ".join(normal) + ".")
    if history:
        lines.append("Recent actions: " + "; ".join(f"{h['t']} {h['message']}" for h in history[-5:]))
    lines.append(f"Signed in: {user[0]} ({user[1]}). Local time {time.strftime('%H:%M')}.")
    if focus:
        lines.append(f"The user is pointing at or looking at: {part_names.get(focus, focus)}.")
    return "\n".join(lines)
