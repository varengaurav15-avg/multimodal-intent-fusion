"""Nova's free cloud brain (assistant/free_cloud.py) and the Claude -> free -> local chain."""
import json

from canvas_app.assistant.cloud import BrainLLM, CloudChain, describe
from canvas_app.assistant.free_cloud import FreeCloudLLM, read_stream, sse_events, to_openai
from tests.test_agent import ToolLLM

SCHEMA = {"type": "object", "properties": {"command": {"type": "string", "enum": ["tighten", "mark"]},
                                           "part": {"type": "string"}}}
TOOLS = [{"type": "function", "function": {"name": "do_action", "description": "act", "parameters": SCHEMA}}]


def chunk(text=None, tool=None, finish=None):
    delta = {}
    if text:
        delta["content"] = text
    if tool:
        delta["tool_calls"] = [tool]
    return {"choices": [{"delta": delta, "finish_reason": finish}]}


class FakeResponse:
    def __init__(self, status, lines=(), payload=None):
        self.status_code, self._lines, self._payload = status, list(lines), payload
        self.text = "error"

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return b""

    def iter_lines(self):
        return iter(self._lines)

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeHTTP:
    def __init__(self, models=("llama-3.3-70b-versatile", "openai/gpt-oss-120b"), replies=(), status=200):
        self.models, self.replies, self.status, self.bodies = list(models), list(replies), status, []

    def get(self, url, headers=None):
        return FakeResponse(self.status, payload={"data": [{"id": m} for m in self.models]})

    def stream(self, method, url, headers=None, json=None):
        self.bodies.append(json)
        lines = ["data: " + __import__("json").dumps(c) for c in self.replies.pop(0)] + ["data: [DONE]"]
        return FakeResponse(self.status, lines)


def test_history_gets_tool_ids_and_names_are_redacted():
    msgs = [{"role": "system", "content": "Facts. Technician: Varun."},
            {"role": "user", "content": "Varun here, tighten bolt 4 and mark it"},
            {"role": "assistant", "content": "On it.", "raw": object(),
             "tool_calls": [{"function": {"name": "do_action", "arguments": {"command": "tighten", "part": "bolt_4"}}},
                            {"function": {"name": "do_action", "arguments": {"command": "mark", "part": "bolt_4"}}}]},
            {"role": "tool", "content": "Done: tightened."},
            {"role": "user", "content": "thanks"}]
    out = to_openai(msgs, lambda s: s.replace("Varun", "the technician"))
    assert out[0]["role"] == "system" and "Varun" not in json.dumps(out)
    calls = out[2]["tool_calls"]
    assert [c["id"] for c in calls] == ["call_0001", "call_0002"]
    assert json.loads(calls[0]["function"]["arguments"]) == {"command": "tighten", "part": "bolt_4"}
    assert out[3] == {"role": "tool", "tool_call_id": "call_0001", "content": "Done: tightened."}
    assert out[4]["tool_call_id"] == "call_0002" and out[4]["content"].startswith("Skipped")   # no result came
    assert out[5] == {"role": "user", "content": "thanks"}


def test_stream_joins_tool_pieces_validates_and_never_runs_a_cut_off_call():
    parts = [chunk("On "), chunk("it."),
             chunk(tool={"index": 0, "function": {"name": "do_action", "arguments": '{"command": "tigh'}}),
             chunk(tool={"index": 0, "function": {"arguments": 'ten", "part": "bolt_4", "extra": 1}'}}),
             chunk(tool={"index": 1, "function": {"name": "do_action", "arguments": '{"command": "explode"}'}},
                   finish="tool_calls")]
    got = list(read_stream(iter(parts), {"do_action": SCHEMA}))
    assert got[:4] == [("text", "On "), ("text", "it."), ("tool", "do_action", {"command": "tighten", "part": "bolt_4"}),
                       ("tool", "do_action", {})]                    # unknown command dropped by the schema
    assert got[4][0] == "raw" and len(got[4][1]["openai"]["tool_calls"]) == 2
    cut = [chunk(tool={"index": 0, "function": {"name": "do_action", "arguments": '{"comm'}}, finish="length")]
    assert list(read_stream(iter(cut), {"do_action": SCHEMA})) == []
    assert list(sse_events(iter(['data: {"a": 1}', "", ": keep-alive", "data: [DONE]", 'data: {"b": 2}']))) == [{"a": 1}]


def test_check_picks_the_strongest_offered_model_and_needs_a_key():
    c = FreeCloudLLM(key="k", http=FakeHTTP())
    assert c.check() and c.ready and c.model == "openai/gpt-oss-120b"
    assert not FreeCloudLLM(key="").ready and FreeCloudLLM(key="").client is None
    bad = FreeCloudLLM(key="wrong", http=FakeHTTP(status=401))
    assert not bad.check() and bad.error == "no valid API key"


class Failing:
    label, model, error, client = "Claude", "x", "", object()

    def __init__(self):
        self.ready, self.marked = True, None

    def stream_tools(self, *a, **k):
        raise ConnectionError("offline")
        yield  # pragma: no cover

    def mark_down(self, why):
        self.ready, self.marked = False, why

    def watch(self, *a, **k):
        pass


def test_chain_tries_claude_then_the_free_model_then_local():
    free = FreeCloudLLM(key="k", http=FakeHTTP(replies=[[chunk("Free answer.", finish="stop")]]))
    free.check()
    claude = Failing()
    chain = CloudChain([claude, free])
    brain = BrainLLM(chain, lambda: ToolLLM([[("text", "Local.")]]))
    assert list(brain.stream_tools([{"role": "user", "content": "q"}], TOOLS)) == [("text", "Free answer.")]
    assert claude.marked and chain.last is free and brain.last_source == "cloud"
    assert free.client.bodies[0]["tools"][0]["function"]["name"] == "do_action"
    assert describe(chain) == ("ok", "Groq free (openai/gpt-oss-120b) in the cloud; local model as backup")
    # the free tier's limit reached: answered locally, nothing shown to the user
    free.client.status = 429
    free.client.replies = [[chunk("x")], [chunk("x")]]            # every offered model says "limit"
    assert list(brain.stream_tools([{"role": "user", "content": "q"}], [])) == [("text", "Local.")]
    assert not free.ready and free.error == "free limit reached for now" and describe(chain)[0] == "warn"


def test_model_choice_never_takes_a_speech_or_embedding_model():
    from canvas_app.assistant.free_cloud import pick_model
    assert pick_model(["whisper-large-v3", "llama-guard-4", "llama-3.3-70b-versatile"]) == "llama-3.3-70b-versatile"
    assert pick_model(["text-embedding-004", "gemini-9-flash", "gemini-9-pro"]) == "gemini-9-flash"
    assert pick_model(["a", "b"], wanted="b") == "b" and pick_model(["embed-x"]) == ""


def test_second_slot_reads_its_own_settings(monkeypatch):
    import canvas_app.assistant.free_cloud as fc
    env = {"NOVA_FREE2_KEY": "g", "NOVA_FREE2_URL": "https://generativelanguage.googleapis.com/v1beta/openai",
           "NOVA_FREE_KEY": "q"}
    monkeypatch.setattr(fc, "user_env", lambda n: env.get(n, ""))
    gem, groq = fc.FreeCloudLLM(slot="2", http=FakeHTTP()), fc.FreeCloudLLM(http=FakeHTTP())
    assert (gem.key, gem.label) == ("g", "Gemini free") and (groq.key, groq.label) == ("q", "Groq free")


def test_gemini_thought_signatures_go_back_with_the_history():
    sig = {"extra_content": {"google": {"thought_signature": "abc"}}}
    parts = [chunk(tool={"index": 0, "id": "fc_1", "function": {"name": "do_action",
                                                                "arguments": '{"command": "tighten", "part": "bolt_4"}'}, **sig},
                   finish="tool_calls")]
    got = list(read_stream(iter(parts), {"do_action": SCHEMA}))
    raw = got[-1][1]
    assert raw["openai"]["tool_calls"][0]["extra_content"] == sig["extra_content"]
    history = [{"role": "user", "content": "tighten bolt 4"},
               {"role": "assistant", "content": "", "raw": raw,
                "tool_calls": [{"function": {"name": "do_action", "arguments": {"command": "tighten", "part": "bolt_4"}}}]},
               {"role": "tool", "content": "Done: tightened."}]
    out = to_openai(history)
    assert out[1]["tool_calls"][0]["id"] == "fc_1" and out[1]["tool_calls"][0]["extra_content"] == sig["extra_content"]
    assert out[2] == {"role": "tool", "tool_call_id": "fc_1", "content": "Done: tightened."}
    # Claude never gets a free model's reply as its own blocks
    from canvas_app.assistant.cloud import to_anthropic
    _, msgs = to_anthropic(history)
    assert msgs[1]["content"][0]["type"] == "tool_use" and msgs[1]["content"][0]["name"] == "do_action"


class QuotaHTTP(FakeHTTP):
    """Gemini-like: each model has its own daily limit; gemini-3-flash-preview's is used up."""

    def __init__(self, spent=("gemini-3-flash-preview",), effort_400=()):
        super().__init__(models=("gemini-3-flash-preview", "gemini-2.5-flash", "gemini-3.5-flash-lite",
                                 "text-embedding-004"))
        self.spent, self.effort_400 = set(spent), set(effort_400)

    def stream(self, method, url, headers=None, json=None):
        self.bodies.append(json)
        if json["model"] in self.spent:
            r = FakeResponse(429)
            r.text = 'Quota exceeded for GenerateRequestsPerDayPerProjectPerModel-FreeTier. Please retry in 14h1m14s.'
            return r
        if json["model"] in self.effort_400 and "reasoning_effort" in json:
            return FakeResponse(400)
        lines = ["data: " + __import__("json").dumps(chunk(f"From {json['model']}.", finish="stop")), "data: [DONE]"]
        return FakeResponse(200, lines)


def test_a_model_at_its_free_limit_hands_over_to_the_next_one():
    from canvas_app.assistant.free_cloud import model_order
    http = QuotaHTTP()
    c = FreeCloudLLM(key="k", url="https://generativelanguage.googleapis.com/v1beta/openai", http=http)
    assert c.check() and c.models == ["gemini-3-flash-preview", "gemini-2.5-flash", "gemini-3.5-flash-lite"]
    got = list(c.stream_tools([{"role": "user", "content": "q"}], TOOLS))
    assert got[0] == ("text", "From gemini-2.5-flash.") and c.model == "gemini-2.5-flash"
    # the spent model is skipped from now on (no wasted request) until its limit resets (~14 h)
    http.bodies.clear()
    list(c.stream_tools([{"role": "user", "content": "q"}], []))
    assert [b["model"] for b in http.bodies] == ["gemini-2.5-flash"] and c.ready
    # all used up: not ready (the chain goes local at once), and a request fails fast with a 429
    http.spent |= {"gemini-2.5-flash", "gemini-3.5-flash-lite"}
    try:
        list(c.stream_tools([{"role": "user", "content": "q"}], []))
        raise AssertionError("should have failed")
    except Exception as exc:  # noqa: BLE001
        assert getattr(exc, "status", None) == 429
    assert not c.ready
    assert model_order(["whisper-1", "llama-3.3-70b-versatile", "openai/gpt-oss-120b"]) == [
        "openai/gpt-oss-120b", "llama-3.3-70b-versatile"]


def test_a_model_refusing_reasoning_effort_is_retried_without_it_and_remembered():
    http = QuotaHTTP(spent=(), effort_400=("gemini-3-flash-preview",))
    c = FreeCloudLLM(key="k", url="https://generativelanguage.googleapis.com/v1beta/openai", http=http)
    c.check()
    got = list(c.stream_tools([{"role": "user", "content": "q"}], []))
    assert got[0] == ("text", "From gemini-3-flash-preview.")
    assert "reasoning_effort" in http.bodies[0] and "reasoning_effort" not in http.bodies[1]
    http.bodies.clear()
    list(c.stream_tools([{"role": "user", "content": "q"}], []))
    assert len(http.bodies) == 1 and "reasoning_effort" not in http.bodies[0]


def test_retry_time_is_read_from_the_limit_message():
    from canvas_app.assistant.free_cloud import retry_after_s
    assert retry_after_s("Please retry in 14h1m14s.") == 14 * 3600 + 74
    assert abs(retry_after_s("Rate limit reached. Please try again in 7.66s.") - 7.66) < 1e-6
    assert retry_after_s("try again in 1m30.5s") == 90.5
    assert retry_after_s('{"retryDelay": "50s"}') == 50
    assert retry_after_s("", header="12") == 12
    assert retry_after_s("Requests per day (RPD): Limit 100") == 3600
    assert retry_after_s("busy") == 60


def test_gemini_tool_calls_without_an_index_stay_separate():
    """Gemini's OpenAI-compatible stream sends whole calls with no "index" (17 Dec: "rememberremember")."""
    from canvas_app.assistant.free_cloud import read_stream
    chunks = [{"choices": [{"delta": {"tool_calls": [
        {"id": "a", "type": "function", "function": {"name": "remember", "arguments": '{"text": "lives in Pune"}'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [
        {"id": "b", "type": "function", "function": {"name": "remember", "arguments": '{"text": "likes tea"}'}}]}}]},
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}]
    sch = {"remember": {"type": "object", "properties": {"text": {"type": "string"}}},
           "weather": {"type": "object", "properties": {"place": {"type": "string"}}}}
    out = [x for x in read_stream(iter(chunks), sch) if x[0] == "tool"]
    assert out == [("tool", "remember", {"text": "lives in Pune"}), ("tool", "remember", {"text": "likes tea"})]
    split = [{"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c", "function": {"name": "weather", "arguments": '{"pla'}}]}}]},
             {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'ce": "Pune"}'}}]}}]}]
    assert [x for x in read_stream(iter(split), sch) if x[0] == "tool"] == [("tool", "weather", {"place": "Pune"})]
