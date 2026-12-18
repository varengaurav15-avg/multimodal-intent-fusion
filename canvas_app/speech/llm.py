"""Local LLM through Ollama (runs on the laptop GPU, no internet needed).

Two jobs:
  * interpret(): map a transcript onto the actions possible RIGHT NOW. The JSON schema only
    allows command names and target ids that exist, so the LLM cannot invent an action.
  * answer(): short spoken answers to questions about the job ("what's left?").
Every call has a timeout; on timeout or error the caller falls back to the fixed-vocabulary
parser, so the demo never stalls.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

DEFAULT_MODELS = ("qwen3.5:4b", "qwen3:4b", "llama3.2:3b")
# ONE context size for every call: Ollama reloads the model (5-10 s) whenever it changes, and the
# agent's prompt (facts + tools) is ~3.2k tokens before memory and tool results (12 Dec).
NUM_CTX = 8192


@dataclass
class LLMResult:
    ok: bool
    data: Dict[str, Any]
    latency_ms: float
    model: str
    error: str = ""


class LocalLLM:
    def __init__(self, models: Sequence[str] = DEFAULT_MODELS, host: Optional[str] = None,
                 timeout_s: float = 4.0) -> None:
        import ollama
        self.client = ollama.Client(host=host) if host else ollama.Client()
        # streaming answers: give up if the model stalls this long between pieces (first token included)
        self.stream_client = ollama.Client(host=host, timeout=10.0) if host else ollama.Client(timeout=10.0)
        self.timeout_s = timeout_s
        self.model = ""
        self.available: List[str] = []
        self._pool = cf.ThreadPoolExecutor(max_workers=2, thread_name_prefix="llm")
        names: List[str] = []
        try:
            listed = self.client.list()
            items = getattr(listed, "models", None)
            if items is None and isinstance(listed, dict):
                items = listed.get("models", [])
            for m in items or []:
                n = getattr(m, "model", None) or (m.get("model") or m.get("name") if isinstance(m, dict) else None)
                if n:
                    names.append(str(n))
        except Exception:  # noqa: BLE001 - Ollama not running
            names = []
        self.available = names
        for m in models:
            if m in names or (":" not in m and any(n.split(":")[0] == m for n in names)):
                self.model = m
                break
        if not self.model and names:
            chat_models = [n for n in names if "embed" not in n]
            self.model = chat_models[0] if chat_models else ""

    @property
    def ready(self) -> bool:
        return bool(self.model)

    def _chat(self, messages: List[Dict[str, str]], schema: Optional[Dict[str, Any]], max_tokens: int) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = dict(model=self.model, messages=messages, keep_alive="2h",
                                      options={"temperature": 0, "num_predict": max_tokens, "num_ctx": NUM_CTX})
        if schema is not None:
            kwargs["format"] = schema
        try:
            resp = self.client.chat(think=False, **kwargs)
        except TypeError:
            resp = self.client.chat(**kwargs)
        content = resp["message"]["content"] if isinstance(resp, dict) else resp.message.content
        return json.loads(content) if schema is not None else {"text": content}

    def call(self, messages: List[Dict[str, str]], schema: Optional[Dict[str, Any]] = None,
             max_tokens: int = 200, timeout_s: Optional[float] = None) -> LLMResult:
        if not self.ready:
            return LLMResult(False, {}, 0.0, "", "no LLM model available")
        t0 = time.perf_counter()
        fut = self._pool.submit(self._chat, messages, schema, max_tokens)
        try:
            data = fut.result(timeout=timeout_s or self.timeout_s)
            return LLMResult(True, data, (time.perf_counter() - t0) * 1000, self.model)
        except cf.TimeoutError:
            return LLMResult(False, {}, (time.perf_counter() - t0) * 1000, self.model, "timeout")
        except Exception as exc:  # noqa: BLE001
            return LLMResult(False, {}, (time.perf_counter() - t0) * 1000, self.model, repr(exc))

    def stream(self, messages: List[Dict[str, str]], max_tokens: int = 160, temperature: float = 0.3):
        """Yield the reply text piece by piece (open conversation). Stop iterating to abort:
        closing the generator closes the HTTP stream and Ollama stops generating."""
        kwargs: Dict[str, Any] = dict(model=self.model, messages=messages, keep_alive="2h", stream=True,
                                      options={"temperature": temperature, "num_predict": max_tokens,
                                               "num_ctx": NUM_CTX})
        try:
            it = self.stream_client.chat(think=False, **kwargs)
        except TypeError:
            it = self.stream_client.chat(**kwargs)
        for part in it:
            msg = part["message"] if isinstance(part, dict) else part.message
            text = msg["content"] if isinstance(msg, dict) else msg.content
            if text:
                yield text

    def stream_tools(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], max_tokens: int = 220,
                     temperature: float = 0.3):
        """Like stream(), but the model may also call tools (the assistant as an agent). Yields
        ("text", piece) while it talks and ("tool", name, arguments) for each tool call."""
        kwargs: Dict[str, Any] = dict(model=self.model, messages=messages, tools=tools, keep_alive="2h",
                                      stream=True, options={"temperature": temperature, "num_predict": max_tokens,
                                                            "num_ctx": NUM_CTX})
        try:
            it = self.stream_client.chat(think=False, **kwargs)
        except TypeError:
            it = self.stream_client.chat(**kwargs)
        for part in it:
            msg = part["message"] if isinstance(part, dict) else part.message
            text = msg["content"] if isinstance(msg, dict) else msg.content
            if text:
                yield ("text", text)
            calls = (msg.get("tool_calls") if isinstance(msg, dict) else getattr(msg, "tool_calls", None)) or []
            for c in calls:
                fn = c["function"] if isinstance(c, dict) else c.function
                name = fn["name"] if isinstance(fn, dict) else fn.name
                args = fn["arguments"] if isinstance(fn, dict) else fn.arguments
                yield ("tool", str(name), tool_args(args))

    def warmup(self) -> LLMResult:
        return self.call([{"role": "user", "content": "Reply with the word ready."}], None, 5, timeout_s=60)


def tool_args(args: Any) -> Dict[str, Any]:
    """A tool call's arguments as a dict, whatever the model sent: a dict, a JSON string, or junk
    (a small model can write broken JSON; that must become an empty call, not a crashed answer)."""
    if isinstance(args, dict):
        return dict(args)
    if isinstance(args, (str, bytes)):
        try:
            data = json.loads(args or "{}")
        except (TypeError, ValueError):
            return {}
        return dict(data) if isinstance(data, dict) else {}
    try:
        return dict(args or {})
    except (TypeError, ValueError):
        return {}


def interpret_schema(commands: Sequence[str], target_ids: Sequence[str],
                     pending_question: bool = False) -> Dict[str, Any]:
    """Command first (the model decides the rest in that light). confirm/cancel/choice only exist
    while the system is asking something: otherwise the model labelled plain commands 'confirm'."""
    tid = list(target_ids) or ["none"]
    intents = ["command", "question", "other"] + (["confirm", "cancel", "choice"] if pending_question else [])
    props: Dict[str, Any] = {
        "command": {"type": "string", "enum": list(commands) + ["none"]},
        "target_mode": {"type": "string", "enum": ["named", "pointed", "none"]},
        "targets": {"type": "array", "maxItems": 3, "items": {
            "type": "object",
            "properties": {"id": {"type": "string", "enum": tid}, "p": {"type": "number"}},
            "required": ["id", "p"]}},
        "command_confidence": {"type": "number"},
        "intent": {"type": "string", "enum": intents},
    }
    required = list(props)
    if pending_question:
        props["choice"] = {"type": "integer", "enum": [0, 1, 2]}
        required.append("choice")
    props["reply"] = {"type": "string", "maxLength": 80}
    required.append("reply")
    return {"type": "object", "properties": props, "required": required}


def interpret_messages(text: str, commands: Dict[str, str], targets: Dict[str, str], context: str,
                       pending_question: bool = False) -> List[Dict[str, str]]:
    cmd_lines = "\n".join(f"- {k}: {v}" for k, v in commands.items())
    tgt_lines = "\n".join(f"- {k}: {v}" for k, v in list(targets.items())[:120])
    asking = ("The system has just asked the technician a yes/no or two-option question. intent: "
              "'confirm' for yes/go ahead, 'cancel' for no/stop, 'choice' when they pick option 1 or 2 "
              "(set choice; 0 otherwise). " if pending_question else "")
    system = (
        "You are the voice interface of a hands-free AR maintenance assistant for a jet engine. "
        "Map what the technician said onto ONE of the allowed commands and, if it names a part, "
        "the part ids it most likely means with probabilities that sum to 1. Ordinals are part "
        "numbers: 'the third probe' is EGT probe 3, 'seventh blade' is fan blade 7. "
        "If they say this/that/here/there/it instead of naming a part, set target_mode to 'pointed' "
        "and leave targets empty (the pointing hand decides). If unsure, lower command_confidence. "
        "Never invent commands or parts. intent: 'command' when they ask for an action, 'question' "
        "when they ask something, 'other' for chit-chat. " + asking +
        "reply: at most 8 words, saying what you will do or answering the question from the context.\n\n"
        f"Allowed commands:\n{cmd_lines}\n\nParts on screen:\n{tgt_lines}\n\nContext:\n{context}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": text}]
