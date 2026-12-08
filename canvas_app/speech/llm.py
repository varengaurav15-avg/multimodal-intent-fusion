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
                                      options={"temperature": 0, "num_predict": max_tokens, "num_ctx": 4096})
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

    def warmup(self) -> LLMResult:
        return self.call([{"role": "user", "content": "Reply with the word ready."}], None, 5, timeout_s=60)


def interpret_schema(commands: Sequence[str], target_ids: Sequence[str]) -> Dict[str, Any]:
    tid = list(target_ids) or ["none"]
    return {
        "type": "object",
        "properties": {
            "intent": {"type": "string", "enum": ["command", "question", "confirm", "cancel", "choice", "other"]},
            "command": {"type": "string", "enum": list(commands) + ["none"]},
            "command_confidence": {"type": "number"},
            "target_mode": {"type": "string", "enum": ["named", "pointed", "none"]},
            "targets": {"type": "array", "maxItems": 3, "items": {
                "type": "object",
                "properties": {"id": {"type": "string", "enum": tid}, "p": {"type": "number"}},
                "required": ["id", "p"]}},
            "choice": {"type": "integer"},
            "reply": {"type": "string"},
        },
        "required": ["intent", "command", "command_confidence", "target_mode", "targets", "reply"],
    }


def interpret_messages(text: str, commands: Dict[str, str], targets: Dict[str, str], context: str
                       ) -> List[Dict[str, str]]:
    cmd_lines = "\n".join(f"- {k}: {v}" for k, v in commands.items())
    tgt_lines = "\n".join(f"- {k}: {v}" for k, v in list(targets.items())[:120])
    system = (
        "You are the voice interface of a hands-free AR maintenance assistant for a jet engine. "
        "Map what the technician said onto ONE of the allowed commands and, if it refers to a part, "
        "the part ids it most likely means with probabilities that sum to 1. "
        "If they say this/that/here/there/it instead of naming a part, set target_mode to 'pointed' "
        "and leave targets empty (the pointing hand decides). If unsure, lower command_confidence. "
        "Never invent commands or parts. intent: 'confirm' for yes/go ahead, 'cancel' for no/stop, "
        "'choice' when they pick one of two options (choice 1 or 2), 'question' when they ask something, "
        "'other' for chit-chat. reply: one short, friendly spoken sentence (max 15 words) saying what "
        "you will do, or answering the question using the context.\n\n"
        f"Allowed commands:\n{cmd_lines}\n\nParts on screen:\n{tgt_lines}\n\nContext:\n{context}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": text}]
