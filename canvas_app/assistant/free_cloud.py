"""Nova's free cloud brain: a large open model on a free API tier (Groq by default; any service with an
OpenAI-compatible chat endpoint works, e.g. Google's Gemini endpoint), between Claude and the local model.

Why: the local qwen3.5:4b is a 4-billion-parameter model; free tiers serve 70-120B open models with tool
calling, often faster than the laptop. No credit card, no cost; limits (requests per minute/day) are far
above what a demo uses. Free tiers may keep prompts to improve their service, so the same rule as for
Claude applies: only the question, recent turns and the fictional job facts are sent, enrolled people's
names are replaced (`cloud.make_redactor`), never audio, video or faces.

`FreeCloudLLM` has the same interface as `cloud.CloudLLM` (ready, watch, mark_down, check, stream,
stream_tools), so `cloud.CloudChain` can try Claude, then this, then the local model.

Free tiers are small: Groq's (16 Dec, every model): 100 requests a day, 8,000 tokens a minute, and one
agent request (~3,400 prompt tokens per round, 2-4 rounds) uses most of a minute. So there are two slots,
tried in order: slot "2" (set_free_key.bat puts Google Gemini there: far higher token limits), then
slot "" (Groq). A 429 ("free limit reached") skips that slot for a minute.

Settings (Windows user environment, set by tools\\set_free_key.bat; never in the repo), slot "" shown,
slot "2" uses NOVA_FREE2_KEY / NOVA_FREE2_URL / NOVA_FREE2_MODEL:
  NOVA_FREE_KEY    the API key
  NOVA_FREE_URL    base URL, default Groq: https://api.groq.com/openai/v1
                   (Gemini: https://generativelanguage.googleapis.com/v1beta/openai)
  NOVA_FREE_MODEL  model id; default: the first available of PREFERRED, else the provider's first model
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

log = logging.getLogger(__name__)

KEY_VAR, URL_VAR, MODEL_VAR = "NOVA_FREE_KEY", "NOVA_FREE_URL", "NOVA_FREE_MODEL"
DEFAULT_URL = "https://api.groq.com/openai/v1"
# strongest first; the list is matched against the provider's own model list at start-up
PREFERRED = ("openai/gpt-oss-120b", "moonshotai/kimi-k2-instruct", "llama-3.3-70b-versatile",
             "qwen/qwen3-32b", "openai/gpt-oss-20b",
             "gemini-3-flash-preview", "gemini-2.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite",
             "gemini-flash-lite-latest", "gemini-2.5-flash-lite")
# how long the model may think before answering (measured 16 Dec with Nova-style tool calls): Gemini's
# default thinking took 20-30 s on 3.x models; off, gemini-3-flash-preview made both calls of "tighten
# bolt 4 and then mark it" in 1.3 s. gemini-3.5/3.8-flash timed out without thinking: not preferred.
# The flash-lite models answer fastest with their own default (3.5-flash-lite: 1.7 s; "minimal" 5.8 s).
REASONING = {"gemini-3-flash-preview": "none", "gemini-2.5-flash": "none", "openai/gpt-oss-120b": "low",
             "openai/gpt-oss-20b": "low"}
# Free tiers count requests per model (Gemini: 20 a day per model; Groq: 100 a day, 8,000 tokens a
# minute), so when one model says "limit reached" (HTTP 429) the next one on this list is used.
MAX_MODELS = 6
NOT_CHAT = ("embed", "whisper", "tts", "guard", "image", "audio", "vision", "moderation", "transcribe", "live")


def chat_models(ids: List[str]) -> List[str]:
    return [i for i in ids if not any(w in i.lower() for w in NOT_CHAT)]


def pick_model(ids: List[str], wanted: str = "") -> str:
    """The model to use: the one asked for if offered, else the strongest preferred one, else a chat
    model whose name says flash / 70b / 120b, else any chat model (never an embedding or speech model)."""
    if wanted and wanted in ids:
        return wanted
    chat = chat_models(ids)
    for name in PREFERRED:
        if name in chat:
            return name
    for hint in ("120b", "70b", "flash"):
        hit = next((i for i in chat if hint in i.lower()), None)
        if hit:
            return hit
    return chat[0] if chat else ""


def model_order(ids: List[str], wanted: str = "") -> List[str]:
    """The models to try in turn: the first pick, then every other preferred model the provider offers."""
    first = pick_model(ids, wanted)
    if not first:
        return []
    chat = chat_models(ids)
    rest = [m for m in PREFERRED if m in chat and m != first]
    return [first, *rest][:MAX_MODELS]


def retry_after_s(text: str, header: str = "") -> float:
    """How long a 429 says to wait: the retry-after header, else "retry in 14h1m14s" / "try again in
    7.66s" / "retryDelay": "50s" in the body, else an hour for a daily quota and a minute otherwise."""
    try:
        if header:
            return max(1.0, float(header))
    except ValueError:
        pass
    m = re.search(r"(?:retry|try again) in\s*(?:(\d+)h)?\s*(?:(\d+)m(?!s))?\s*(?:([\d.]+)s)?", text, re.I)
    if m and any(m.groups()):
        h, mi, sec = (float(g) if g else 0.0 for g in m.groups())
        return max(1.0, h * 3600 + mi * 60 + sec)
    m = re.search(r'"retryDelay"\s*:\s*"([\d.]+)s"', text)
    if m:
        return max(1.0, float(m.group(1)))
    return 3600.0 if re.search(r"per ?day|PerDay|RPD|daily", text, re.I) else COOLDOWN_S


MAX_TOKENS = 1024
COOLDOWN_S = 60.0
CONNECT_S, READ_S = 3.0, 8.0   # free models: a gap of 8 s = move on (19 Dec: 12 s lost on one request)


def user_env(name: str) -> str:
    """A setting from the environment, else (Windows) the value setx saved for new windows."""
    val = os.environ.get(name, "")
    if not val and os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                val = str(winreg.QueryValueEx(k, name)[0])
        except OSError:
            val = ""
    return val.strip()


def to_openai(messages: List[Dict[str, Any]], redact: Callable[[str], str] = lambda s: s) -> List[Dict[str, Any]]:
    """Ollama-style chat messages -> OpenAI chat messages. Tool calls get ids; each "tool" message is
    matched, in order, to the previous turn's calls; a call with no result gets a short "Skipped"."""
    out: List[Dict[str, Any]] = []
    system: List[str] = []
    pending: List[str] = []
    n = 0

    def close_pending() -> None:
        while pending:
            out.append({"role": "tool", "tool_call_id": pending.pop(0),
                        "content": "Skipped: the same call was already made."})

    for m in messages:
        role = m.get("role")
        if role == "system":
            system.append(redact(str(m.get("content", ""))))
            continue
        if role == "tool":
            if pending:
                out.append({"role": "tool", "tool_call_id": pending.pop(0),
                            "content": redact(str(m.get("content", ""))) or "(no result)"})
            continue
        close_pending()
        raw = m.get("raw")
        if role == "assistant" and isinstance(raw, dict) and "openai" in raw:
            # this model's own reply, exact: Gemini 3 rejects (HTTP 400) a tool-call history without the
            # thought signatures it sent with the calls
            msg = dict(raw["openai"])
            if msg.get("content"):
                msg["content"] = redact(str(msg["content"]))
            pending.extend(c["id"] for c in msg.get("tool_calls") or [])
            out.append(msg)
            continue
        if role == "assistant":
            calls = []
            for c in m.get("tool_calls") or []:
                fn = c.get("function", {})
                n += 1
                tid = f"call_{n:04d}"
                pending.append(tid)
                args = fn.get("arguments") or {}
                calls.append({"id": tid, "type": "function",
                              "function": {"name": fn.get("name", ""),
                                           "arguments": args if isinstance(args, str) else json.dumps(args)}})
            text = redact(str(m.get("content") or "")).strip()
            if calls:
                out.append({"role": "assistant", "content": text or None, "tool_calls": calls})
            elif text:
                out.append({"role": "assistant", "content": text})
            continue
        out.append({"role": "user", "content": redact(str(m.get("content", ""))) or "..."})
    close_pending()
    head = [{"role": "system", "content": "\n\n".join(system)}] if system else []
    return head + out


def parse_args(text: str) -> Dict[str, Any]:
    try:
        v = json.loads(text or "{}")
        return v if isinstance(v, dict) else {}
    except (ValueError, TypeError):
        return {}


def sse_events(lines: Iterator[str]) -> Iterator[Dict[str, Any]]:
    """Server-sent events of a streamed chat completion -> the JSON chunks."""
    for line in lines:
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            yield json.loads(data)
        except ValueError:
            continue


def _call_index(calls: Dict[int, Dict[str, Any]], tc: Dict[str, Any], fn: Dict[str, Any]) -> int:
    """Which call a streamed tool-call piece belongs to. OpenAI and Groq number them ("index"); Gemini's
    OpenAI-compatible stream sends each call whole WITHOUT an index (17 Dec: two calls in one answer were
    glued into "rememberremember" with unreadable arguments, and the next request failed with HTTP 400)."""
    if tc.get("index") is not None:
        return int(tc["index"])
    if not calls:
        return 0
    if tc.get("id"):
        for i, c in calls.items():
            if c["id"] == tc["id"]:
                return i
    last = max(calls)
    if (tc.get("id") and calls[last]["id"]) or (fn.get("name") and calls[last]["name"]):
        return last + 1                                  # a new call starts
    return last                                          # a continuation of the last call


def read_stream(chunks: Iterator[Dict[str, Any]], schemas: Dict[str, Dict[str, Any]]
                ) -> Iterator[Tuple[Any, ...]]:
    """Chat-completion chunks -> ("text", piece)... then ("tool", name, args) per call (only when the
    answer was not cut off) and ("raw", {"openai": the assistant message}) for the history. Tool-call
    pieces arrive split by index and are joined first; their ids and any extra fields the provider
    sends (Gemini's thought signatures) are kept for the next round."""
    from canvas_app.assistant.cloud import _schema_ok
    calls: Dict[int, Dict[str, Any]] = {}
    finish = None
    text = ""
    for ch in chunks:
        for choice in ch.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content"):
                text += delta["content"]
                yield ("text", delta["content"])
            for tc in delta.get("tool_calls") or []:
                fn = tc.get("function") or {}
                c = calls.setdefault(_call_index(calls, tc, fn), {"name": "", "args": "", "id": "", "extra": {}})
                c["name"] += fn.get("name") or ""
                c["args"] += fn.get("arguments") or ""
                c["id"] = c["id"] or tc.get("id") or ""
                for k, v in tc.items():
                    if k not in ("index", "id", "type", "function"):
                        c["extra"][k] = v
            finish = choice.get("finish_reason") or finish
    if finish == "length":
        return                                     # a cut-off tool input is never run
    kept = []
    for i in sorted(calls):
        c = calls[i]
        if not c["name"]:
            continue
        yield ("tool", c["name"], _schema_ok(schemas.get(c["name"], {}), parse_args(c["args"])))
        kept.append({"id": c["id"] or f"call_{i:04d}", "type": "function",
                     "function": {"name": c["name"], "arguments": c["args"] or "{}"}, **c["extra"]})
    if kept:
        yield ("raw", {"openai": {"role": "assistant", "content": text or None, "tool_calls": kept}})


class FreeCloudLLM:
    """A free-tier open model over an OpenAI-compatible API, same interface as CloudLLM."""

    def __init__(self, redact: Callable[[str], str] = lambda s: s, key: Optional[str] = None,
                 url: Optional[str] = None, model: Optional[str] = None, http: Any = None, slot: str = "") -> None:
        self.redact = redact
        var = lambda name: name.replace("NOVA_FREE", f"NOVA_FREE{slot}")
        self.key = user_env(var(KEY_VAR)) if key is None else key
        self.url = (url or user_env(var(URL_VAR)) or DEFAULT_URL).rstrip("/")
        self.model = model or user_env(var(MODEL_VAR))
        host = self.url.split("//")[-1].split("/")[0]
        self.label = "Gemini free" if "googleapis" in host else "Groq free" if "groq" in host else "free cloud"
        self.error = "not checked yet"
        self.verified = False
        self._down_until = 0.0
        self._lock = threading.Lock()
        self.models: List[str] = [self.model] if self.model else []
        self._spent: Dict[str, float] = {}       # model -> monotonic time its free limit resets
        self._no_effort: set = set()             # models that refused reasoning_effort
        self.client = None
        if self.key:
            if http is None:
                import httpx
                http = httpx.Client(timeout=httpx.Timeout(READ_S, connect=CONNECT_S))
            self.client = http
        else:
            self.error = "no API key"

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}

    def available(self) -> List[str]:
        now = time.monotonic()
        return [m for m in self.models if self._spent.get(m, 0.0) <= now]

    @property
    def ready(self) -> bool:
        return (self.client is not None and self.verified and time.monotonic() >= self._down_until
                and bool(self.available()))

    def spent(self, model: str, wait_s: float) -> None:
        """This model's free limit is reached: skip it until it resets."""
        with self._lock:
            self._spent[model] = time.monotonic() + wait_s
        log.warning("%s: %s at its free limit for %.0f s", self.label, model, wait_s)

    def why(self, exc: BaseException) -> str:
        return reason(exc)

    def mark_down(self, why: str) -> None:
        with self._lock:
            self._down_until = time.monotonic() + COOLDOWN_S
            self.error = why
        log.warning("free cloud assistant unavailable for %.0f s: %s", COOLDOWN_S, why)

    def check(self) -> bool:
        """Is the service reachable with this key? Lists its models (free) and picks one."""
        if self.client is None:
            return False
        try:
            r = self.client.get(f"{self.url}/models", headers=self._headers())
            if r.status_code >= 400:
                raise HTTPError(r.status_code, "")
            ids = [str(m.get("id", "")).removeprefix("models/") for m in r.json().get("data", [])]
            order = model_order(ids, self.model)
            if not order:
                raise RuntimeError("no model offered")
            self.models = order
            self.model = (self.available() or order)[0]
            with self._lock:
                self._down_until, self.error, self.verified = 0.0, "", True
            return True
        except Exception as exc:  # noqa: BLE001
            self.mark_down(reason(exc))
            return False

    def watch(self, on_change: Callable[[], None] = lambda: None, every_s: float = COOLDOWN_S) -> None:
        def loop() -> None:
            was = None
            while True:
                if not self.ready:
                    self.check()
                if self.ready != was:
                    was = self.ready
                    try:
                        on_change()
                    except Exception:  # noqa: BLE001
                        log.exception("free cloud status callback failed")
                time.sleep(every_s if not self.ready else 5.0)
        if self.client is not None:
            threading.Thread(target=loop, daemon=True, name="free-cloud-check").start()

    def _body(self, model: str, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Dict[str, Any]:
        body: Dict[str, Any] = {"model": model, "messages": to_openai(messages, self.redact),
                                "stream": True, "temperature": 0.0, "max_tokens": MAX_TOKENS}
        if model in REASONING and model not in self._no_effort:
            body["reasoning_effort"] = REASONING[model]
        if tools:
            body["tools"] = [t if "function" in t else {"type": "function", "function": t} for t in tools]
            body["tool_choice"] = "auto"
        return body

    def stream_tools(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]],
                     max_tokens: int = 0, temperature: float = 0.0) -> Iterator[Tuple[Any, ...]]:
        """Streams the answer of the first model that is not at its free limit. A 429 before the answer
        starts moves on to the next model; a 400 that may come from reasoning_effort is retried once
        without it. Nothing has been said yet when either happens, so the switch is invisible."""
        tools = [t if "function" in t else {"type": "function", "function": t} for t in tools or []]
        schemas = {t["function"]["name"]: t["function"].get("parameters", {}) for t in tools}
        last: Optional[HTTPError] = None
        for model in self.available():
            for _ in range(2):
                body = self._body(model, messages, tools)
                with self.client.stream("POST", f"{self.url}/chat/completions", headers=self._headers(),
                                        json=body) as r:
                    if r.status_code < 400:
                        self.model = model
                        yield from read_stream(sse_events(r.iter_lines()), schemas)
                        return
                    r.read()
                    text = r.text or ""
                    last = HTTPError(r.status_code, text[:200])
                if r.status_code == 400 and "reasoning_effort" in body:
                    self._no_effort.add(model)
                    log.warning("%s: %s refused reasoning_effort, retrying without", self.label, model)
                    continue
                break
            if last is not None and last.status == 429:
                headers = getattr(r, "headers", None) or {}
                self.spent(model, retry_after_s(text, headers.get("retry-after", "")))
                continue
            raise last if last is not None else HTTPError(500, "no answer")
        raise last if last is not None and last.status == 429 else HTTPError(429, "every model at its free limit")

    def stream(self, messages: List[Dict[str, Any]], max_tokens: int = 0, temperature: float = 0.0
               ) -> Iterator[str]:
        for item in self.stream_tools(messages, []):
            if item[0] == "text":
                yield item[1]


class HTTPError(RuntimeError):
    def __init__(self, status: int, text: str) -> None:
        super().__init__(f"HTTP {status}: {text}")
        self.status = status


def reason(exc: BaseException) -> str:
    """A short, plain reason for the pre-flight line (never the key)."""
    status = getattr(exc, "status", None) or getattr(getattr(exc, "response", None), "status_code", None)
    if status in (401, 403):
        return "no valid API key"
    if status == 429:
        return "free limit reached for now"
    name = type(exc).__name__
    if name in ("ConnectError", "ConnectTimeout", "ReadTimeout", "TimeoutException", "ConnectionError"):
        return "no internet"
    return f"HTTP {status}" if status else name
