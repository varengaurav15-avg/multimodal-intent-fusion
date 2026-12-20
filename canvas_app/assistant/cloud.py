"""Nova's cloud brain: Claude over the internet when it is reachable, the local model otherwise.

`CloudLLM` speaks the same small interface as `speech.llm.LocalLLM` (`ready`, `stream`, `stream_tools`),
so `chat.Assistant` does not care which one answers. `BrainLLM` puts the two together: every request
tries Claude first and, if Claude fails before saying anything (no internet, no credit, timeout), the
same request goes to the local model at once, and Claude is skipped for a minute. The demo never
waits on the network and never shows an error.

What is sent: the user's spoken/typed question, the last few turns and the live job facts (the
fictional TF-1 work order). Never video, audio, face data, or the names of enrolled people
(`redact` replaces them before anything leaves the laptop).

Credentials: NOVA_ANTHROPIC_KEY (set by tools\set_claude_key.bat; its own name so that other tools on
this laptop, such as Claude Code, never pick it up), else the SDK's own lookup (ANTHROPIC_API_KEY, an
`ant auth login` profile). Nothing is read from or written to the repo.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

log = logging.getLogger(__name__)

DEFAULT_MODEL = os.environ.get("NOVA_CLOUD_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("NOVA_CLOUD_EFFORT", "low")   # spoken answers: short and fast
MAX_TOKENS = 4096               # thinking counts towards it; the spoken answer itself is a few sentences
COOLDOWN_S = 60.0               # after a failure, use the local model for this long
CONNECT_S, READ_S = 3.0, 15.0   # a slow network must not hold the conversation
FALLBACK_BETA = "server-side-fallback-2026-07-01"


KEY_VAR = "NOVA_ANTHROPIC_KEY"


def nova_key() -> str:
    """Nova's API key: the environment, else (Windows) the value setx saved for new windows."""
    key = os.environ.get(KEY_VAR, "")
    if not key and os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                key = str(winreg.QueryValueEx(k, KEY_VAR)[0])
        except OSError:
            key = ""
    return key.strip()


def _schema_ok(schema: Dict[str, Any], args: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only arguments that match the tool's schema (eager input streaming means the server does
    not validate them). A missing or wrong argument is dropped; the tool itself then reports what is
    missing, so the model can correct it."""
    props = (schema or {}).get("properties", {})
    out: Dict[str, Any] = {}
    for k, v in (args or {}).items():
        spec = props.get(k)
        if spec is None:
            continue
        if "enum" in spec and v not in spec["enum"]:
            continue
        t = spec.get("type")
        if t == "string" and not isinstance(v, str):
            continue
        if t in ("number", "integer") and (isinstance(v, bool) or not isinstance(v, (int, float))):
            continue
        out[k] = v
    return out


def to_anthropic(messages: List[Dict[str, Any]], redact: Callable[[str], str] = lambda s: s
                 ) -> Tuple[str, List[Dict[str, Any]]]:
    """Ollama-style chat messages -> (system, Messages API messages).

    Assistant turns that came from Claude carry their exact content blocks in "raw" (thinking blocks
    must go back unchanged); other assistant turns with tool calls get tool_use blocks with made-up
    ids. "tool" messages become tool_result blocks matched, in order, to the previous turn's tool_use
    ids; a tool_use with no result (a repeated call the agent skipped) gets a short "Skipped" result."""
    system_parts: List[str] = []
    out: List[Dict[str, Any]] = []
    pending_ids: List[str] = []
    results: List[Dict[str, Any]] = []
    n = 0

    def flush_results() -> None:
        nonlocal results, pending_ids
        if pending_ids or results:
            for tid in pending_ids:
                results.append({"type": "tool_result", "tool_use_id": tid,
                                "content": "Skipped: the same call was already made."})
            out.append({"role": "user", "content": results})
        results, pending_ids = [], []

    for m in messages:
        role = m.get("role")
        if role == "system":
            system_parts.append(redact(str(m.get("content", ""))))
            continue
        if role == "tool":
            tid = pending_ids.pop(0) if pending_ids else None
            if tid is not None:
                results.append({"type": "tool_result", "tool_use_id": tid,
                                "content": redact(str(m.get("content", ""))) or "(no result)"})
            continue
        flush_results()
        if role == "assistant":
            raw = m.get("raw")
            if raw and isinstance(raw, list):           # Claude's own blocks (a free model's reply is a dict)
                blocks = list(raw)
                ids = [getattr(b, "id", None) if not isinstance(b, dict) else b.get("id")
                       for b in blocks if (getattr(b, "type", None) if not isinstance(b, dict) else b.get("type"))
                       == "tool_use"]
                pending_ids = [i for i in ids if i]
                out.append({"role": "assistant", "content": blocks})
                continue
            blocks: List[Dict[str, Any]] = []
            text = redact(str(m.get("content") or "")).strip()
            if text:
                blocks.append({"type": "text", "text": text})
            for c in m.get("tool_calls") or []:
                fn = c.get("function", {})
                n += 1
                tid = f"toolu_local_{n:04d}"
                pending_ids.append(tid)
                blocks.append({"type": "tool_use", "id": tid, "name": fn.get("name", ""),
                               "input": fn.get("arguments") or {}})
            if blocks:
                out.append({"role": "assistant", "content": blocks})
            continue
        out.append({"role": "user", "content": redact(str(m.get("content", ""))) or "..."})
    flush_results()
    if not out or out[0]["role"] != "user":
        out.insert(0, {"role": "user", "content": "..."})
    return "\n\n".join(system_parts), out


def to_tools(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for t in tools or []:
        fn = t.get("function", t)
        out.append({"name": fn["name"], "description": fn.get("description", ""),
                    "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
                    "eager_input_streaming": True})
    return out


class CloudLLM:
    """Claude through the Anthropic SDK, with the same streaming interface as LocalLLM."""

    def __init__(self, model: str = DEFAULT_MODEL, redact: Callable[[str], str] = lambda s: s,
                 client: Any = None) -> None:
        self.model, self.redact = model, redact
        self.client = client
        self.error = "not checked yet"
        self.verified = client is not None          # a real client is used only after check() passed
        self._down_until = 0.0
        self._lock = threading.Lock()
        if self.client is None:
            try:
                import anthropic
                key = nova_key()
                if not key:
                    # Only Nova's own key: never other Anthropic credentials found on the machine (and no
                    # failed sign-in attempt every minute when no key was set).
                    self.error = "no key set"
                else:
                    self.client = anthropic.Anthropic(api_key=key, max_retries=0,
                                                      timeout=anthropic.Timeout(READ_S, connect=CONNECT_S))
            except Exception as exc:  # noqa: BLE001 - no SDK or no credentials: local model only
                self.error = f"not set up ({type(exc).__name__})"
                self.client = None

    @property
    def ready(self) -> bool:
        return self.client is not None and self.verified and time.monotonic() >= self._down_until

    def watch(self, on_change: Callable[[], None] = lambda: None, every_s: float = COOLDOWN_S) -> None:
        """Background thread: check now, then again every minute while Claude is unreachable, so the
        brain switches back to the cloud by itself when the network returns."""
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
                        log.exception("cloud status callback failed")
                time.sleep(every_s if not self.ready else 5.0)
        if self.client is not None:
            threading.Thread(target=loop, daemon=True, name="cloud-check").start()

    def mark_down(self, why: str) -> None:
        with self._lock:
            self._down_until = time.monotonic() + COOLDOWN_S
            self.error = why
        log.warning("cloud assistant unavailable for %.0f s: %s", COOLDOWN_S, why)

    def check(self) -> bool:
        """Is Claude reachable with these credentials? (Models API: costs nothing.)"""
        if self.client is None:
            return False
        try:
            self.client.models.retrieve(self.model)
            with self._lock:
                self._down_until, self.error, self.verified = 0.0, "", True
            return True
        except Exception as exc:  # noqa: BLE001
            self.mark_down(reason(exc))
            return False

    def _request(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
        system, msgs = to_anthropic(messages, self.redact)
        kw: Dict[str, Any] = dict(model=self.model, max_tokens=MAX_TOKENS, system=system, messages=msgs,
                                  output_config={"effort": EFFORT},
                                  betas=[FALLBACK_BETA], fallbacks="default")
        if tools:
            kw["tools"] = to_tools(tools)
        return kw

    def stream_tools(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]],
                     max_tokens: int = 0, temperature: float = 0.0) -> Iterator[Tuple[Any, ...]]:
        """Yields ("text", piece) while Claude talks, then ("tool", name, args) for each tool call and
        finally ("raw", content blocks) for the conversation history. Raises on any failure."""
        kw = self._request(messages, tools)
        schemas = {t["function"]["name"]: t["function"].get("parameters", {}) for t in tools or []}
        with self.client.beta.messages.stream(**kw) as stream:
            for event in stream:
                if event.type == "text" and event.text:
                    yield ("text", event.text)
            msg = stream.get_final_message()
        if msg.stop_reason == "refusal":
            return                                        # never run the tools of a refused turn
        uses = [b for b in msg.content if b.type == "tool_use"]
        if uses and msg.stop_reason == "max_tokens":
            return                                        # a cut-off tool input is not run
        for b in uses:
            args = b.input if isinstance(b.input, dict) else {}
            yield ("tool", str(b.name), _schema_ok(schemas.get(b.name, {}), args))
        if uses:
            yield ("raw", list(msg.content))

    def stream(self, messages: List[Dict[str, Any]], max_tokens: int = 0, temperature: float = 0.0
               ) -> Iterator[str]:
        for item in self.stream_tools(messages, []):
            if item[0] == "text":
                yield item[1]


class CloudChain:
    """Several cloud brains in order (Claude, then a free-tier open model, assistant/free_cloud.py): the
    first ready one answers; one that fails before saying anything is skipped for a minute and the next
    gets the same request. Same interface as CloudLLM, so BrainLLM falls back to the local model last."""

    def __init__(self, members: List[Any]) -> None:
        self.members = [m for m in members if m is not None and m.client is not None]
        self.last: Any = None

    @property
    def client(self) -> Any:
        return self.members[0].client if self.members else None

    @property
    def ready(self) -> bool:
        return any(m.ready for m in self.members)

    @property
    def error(self) -> str:
        return "; ".join(f"{getattr(m, 'label', 'Claude')}: {m.error}" for m in self.members if m.error)

    def watch(self, on_change: Callable[[], None] = lambda: None, every_s: float = COOLDOWN_S) -> None:
        for m in self.members:
            m.watch(on_change, every_s)

    def check(self) -> bool:
        return any([m.check() for m in self.members])

    def mark_down(self, why: str) -> None:
        """Members are marked down one by one in _run; nothing more to do."""

    def _run(self, call: Callable[[Any], Iterator[Any]]) -> Iterator[Any]:
        for m in self.members:
            if not m.ready:
                continue
            it = call(m)
            try:
                first = next(it)
            except StopIteration:
                self.last = m
                return
            except Exception as exc:  # noqa: BLE001 - try the next brain
                m.mark_down(getattr(m, "why", reason)(exc))
                continue
            self.last = m
            yield first
            yield from it
            return
        raise RuntimeError("no cloud brain answered")

    def stream_tools(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], **kw: Any):
        return self._run(lambda m: m.stream_tools(messages, tools))

    def stream(self, messages: List[Dict[str, Any]], **kw: Any):
        return self._run(lambda m: m.stream(messages))


class BrainLLM:
    """Claude first, the local model when Claude is unavailable. Same interface as LocalLLM."""

    def __init__(self, cloud: Any, local_fn: Callable[[], Any]) -> None:
        self.cloud, self.local_fn = cloud, local_fn
        self.last_source = "local"

    @property
    def ready(self) -> bool:
        local = self.local_fn()
        return bool((self.cloud is not None and self.cloud.ready) or getattr(local, "ready", False))

    @property
    def using_cloud(self) -> bool:
        return self.cloud is not None and self.cloud.ready

    def _local(self) -> Any:
        local = self.local_fn()
        if local is None or not getattr(local, "ready", False):
            raise RuntimeError("no language model available")
        return local

    @staticmethod
    def _plain(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [{k: v for k, v in m.items() if k != "raw"} for m in messages]

    supports_prefer_local = True

    def _run(self, cloud_call: Callable[[], Iterator[Any]], local_call: Callable[[Any], Iterator[Any]],
             prefer_local: bool = False) -> Iterator[Any]:
        if prefer_local:
            # job requests (the full ~4k-token prompt): the local model answers in ~1-2 s and needs no
            # internet; a free cloud model took 4-12 s to a first word on that prompt (19 Dec, live: 12 s,
            # then a timeout, then the answer's time ran out). The cloud is the fallback here.
            local = self.local_fn()
            if local is not None and getattr(local, "ready", False):
                it = local_call(local)
                try:
                    first = next(it)
                except StopIteration:
                    self.last_source = "local"
                    return
                except Exception:  # noqa: BLE001 - the local model failed before answering: try the cloud
                    pass
                else:
                    self.last_source = "local"
                    yield first
                    yield from it
                    return
        if self.using_cloud:
            it = cloud_call()
            try:
                first = next(it)
            except StopIteration:
                self.last_source = "cloud"
                return
            except Exception as exc:  # noqa: BLE001 - offline, no credit, timeout: answer locally
                self.cloud.mark_down(reason(exc))  # type: ignore[union-attr]
            else:
                self.last_source = "cloud"
                yield first
                yield from it                      # a failure after this keeps what was already said
                return
        self.last_source = "local"
        yield from local_call(self._local())

    def stream_tools(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], **kw: Any):
        prefer_local = bool(kw.pop("prefer_local", False))
        return self._run(lambda: self.cloud.stream_tools(messages, tools),          # type: ignore[union-attr]
                         lambda local: local.stream_tools(self._plain(messages), tools, **kw), prefer_local)

    def stream(self, messages: List[Dict[str, Any]], **kw: Any):
        prefer_local = bool(kw.pop("prefer_local", False))
        return self._run(lambda: self.cloud.stream(messages),                       # type: ignore[union-attr]
                         lambda local: local.stream(self._plain(messages), **kw), prefer_local)


def reason(exc: BaseException) -> str:
    """A short, plain reason for the pre-flight line (never the key, never a stack trace)."""
    name, msg = type(exc).__name__, str(exc).lower()
    if "authentication" in msg or name in ("AuthenticationError", "PermissionDeniedError"):
        return "no valid API key"
    if "credit" in msg or "billing" in msg:
        return "no API credit"
    if name in ("APIConnectionError", "APITimeoutError", "ConnectionError", "ConnectError", "TimeoutError"):
        return "no internet"
    if name == "RateLimitError":
        return "rate limited"
    return name


def make_redactor(names_fn: Callable[[], List[str]]) -> Callable[[str], str]:
    """Replace the names of enrolled people with "the technician" (they stay on this laptop)."""
    import re

    def redact(text: str) -> str:
        names = sorted({n.strip() for n in names_fn() if n and len(n.strip()) >= 2}, key=len, reverse=True)
        for n in names:
            text = re.sub(rf"\b{re.escape(n)}\b", "the technician", text, flags=re.I)
        return text
    return redact


def describe(cloud: Any) -> Tuple[str, str]:
    """Pre-flight line for the assistant's brain."""
    if isinstance(cloud, CloudChain):
        if not cloud.members:
            return "warn", "local model (cloud not set up: no API key)"
        up = [f"{getattr(m, 'label', 'Claude')} ({m.model})" for m in cloud.members if m.ready]
        if up:
            return "ok", f"{' then '.join(up)} in the cloud; local model as backup"
        return "warn", f"local model (cloud unreachable: {cloud.error or 'offline'})"
    if cloud is None or cloud.client is None:
        return "warn", "local model (cloud not set up: no API key)"
    if cloud.ready:
        return "ok", f"Claude in the cloud ({cloud.model}); local model as backup"
    return "warn", f"local model (cloud unreachable: {cloud.error or 'offline'})"
