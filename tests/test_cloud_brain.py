"""Nova's cloud brain (13 Dec): Claude when reachable, the local model otherwise, names never sent."""
from types import SimpleNamespace as NS

from canvas_app.assistant.cloud import BrainLLM, CloudLLM, describe, make_redactor, to_anthropic
from tests.test_agent import ToolLLM, actions
from tests.test_runtime import drain, kinds, make_rt


class FakeStream:
    def __init__(self, reply):
        self.reply = reply

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        for b in self.reply.content:
            if b.type == "text":
                yield NS(type="text", text=b.text)

    def get_final_message(self):
        return self.reply


class FakeClient:
    """Plays scripted replies; records every request. fail=True: no network."""

    def __init__(self, replies, fail=False):
        self.replies, self.fail, self.requests = list(replies), fail, []
        self.beta = NS(messages=NS(stream=self._stream))
        self.models = NS(retrieve=self._retrieve)

    def _retrieve(self, model):
        if self.fail:
            raise ConnectionError("offline")
        return NS(id=model)

    def _stream(self, **kw):
        self.requests.append(kw)
        if self.fail:
            raise ConnectionError("offline")
        return FakeStream(self.replies.pop(0))


def text(t):
    return NS(type="text", text=t)


def tool(i, name, inp):
    return NS(type="tool_use", id=i, name=name, input=inp)


def reply(*blocks, stop="end_turn"):
    return NS(content=list(blocks), stop_reason=stop)


def cloud_with(replies, fail=False, redact=lambda s: s):
    c = CloudLLM(client=FakeClient(replies, fail), redact=redact)
    return c


def test_request_shape_uses_current_api():
    c = cloud_with([reply(text("Hello there."))])
    out = list(c.stream_tools([{"role": "system", "content": "You are Nova."},
                               {"role": "user", "content": "hi"}],
                              [{"type": "function", "function": {"name": "part_info", "description": "d",
                                                                 "parameters": {"type": "object", "properties": {
                                                                     "part": {"type": "string"}}}}}]))
    assert out == [("text", "Hello there.")]
    kw = c.client.requests[0]
    assert kw["model"] == "claude-opus-5-5" and kw["system"] == "You are Nova."
    assert kw["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in kw["betas"]
    assert kw["output_config"] == {"effort": "low"} and "temperature" not in kw and "thinking" not in kw
    assert kw["tools"][0]["input_schema"]["properties"]["part"] and kw["tools"][0]["eager_input_streaming"]


def test_tool_calls_are_validated_and_refusals_never_act():
    spec = [{"type": "function", "function": {"name": "do_action", "parameters": {"type": "object", "properties": {
        "command": {"type": "string", "enum": ["inspect", "mark"]}, "part": {"type": "string"}}}}}]
    c = cloud_with([reply(tool("t1", "do_action", {"command": "explode_everything", "part": "bolt_4", "x": 1}),
                          stop="tool_use"),
                    reply(tool("t2", "do_action", {"command": "mark", "part": "bolt_4"}), stop="refusal"),
                    reply(tool("t3", "do_action", {"command": "mark"}), stop="max_tokens")])
    first = list(c.stream_tools([{"role": "user", "content": "x"}], spec))
    assert first[0] == ("tool", "do_action", {"part": "bolt_4"})        # bad enum and unknown key dropped
    assert first[1][0] == "raw"
    assert list(c.stream_tools([{"role": "user", "content": "x"}], spec)) == []    # refused: nothing runs
    assert list(c.stream_tools([{"role": "user", "content": "x"}], spec)) == []    # cut off: nothing runs


def test_history_conversion_matches_tool_results_to_ids():
    raw = [text("Checking."), tool("toolu_a", "part_info", {"part": "bolt_4"}),
           tool("toolu_b", "part_info", {"part": "bolt_4"})]
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "q"},
            {"role": "assistant", "content": "Checking.", "tool_calls": [], "raw": raw},
            {"role": "tool", "content": "Done: bolt 4 ok", "tool_name": "part_info"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "do_step",
                                                                          "arguments": {"fault": "x"}}}]},
            {"role": "tool", "content": "Waiting: say yes", "tool_name": "do_step"}]
    system, out = to_anthropic(msgs)
    assert system == "S" and [m["role"] for m in out] == ["user", "assistant", "user", "assistant", "user"]
    assert out[1]["content"] is not raw and out[1]["content"] == raw                # Claude's blocks, unchanged
    res = out[2]["content"]
    assert [r["tool_use_id"] for r in res] == ["toolu_a", "toolu_b"]
    assert res[0]["content"] == "Done: bolt 4 ok" and res[1]["content"].startswith("Skipped")
    assert out[3]["content"][0]["type"] == "tool_use" and out[4]["content"][0]["tool_use_id"] == out[3]["content"][0]["id"]


def test_names_of_enrolled_people_never_leave_the_laptop():
    redact = make_redactor(lambda: ["Varun Gaurav", "Varun", "Gaurav"])
    c = cloud_with([reply(text("Hi."))], redact=redact)
    list(c.stream_tools([{"role": "system", "content": "You are talking to Varun Gaurav."},
                         {"role": "user", "content": "my friend gaurav asked about bolt 4"}], []))
    kw = c.client.requests[0]
    blob = str(kw["system"]) + str(kw["messages"])
    assert "varun" not in blob.lower() and "gaurav" not in blob.lower() and "the technician" in blob


def test_offline_or_unset_cloud_falls_back_to_local():
    local = ToolLLM([[("text", "Local answer.")]])
    unverified = CloudLLM(client=FakeClient([reply(text("x"))]))
    unverified.verified = False                                   # never checked: not used
    b = BrainLLM(unverified, lambda: local)
    assert list(b.stream_tools([{"role": "user", "content": "q"}], [])) == [("text", "Local answer.")]
    assert unverified.client.requests == [] and b.last_source == "local"
    # reachable at start, then the network drops mid-demo: the same request is answered locally
    local2 = ToolLLM([[("text", "Local answer.")]])
    flaky = cloud_with([], fail=True)
    b2 = BrainLLM(flaky, lambda: local2)
    assert list(b2.stream_tools([{"role": "user", "content": "q", "raw": None}], [])) == [("text", "Local answer.")]
    assert not flaky.ready and b2.last_source == "local"
    assert "raw" not in local2.seen[0][0]                         # the local model gets plain messages
    assert describe(flaky)[0] == "warn" and describe(None)[0] == "warn"


def test_check_switches_back_when_the_network_returns():
    c = CloudLLM(client=FakeClient([], fail=True))
    c.verified = False
    assert not c.check() and not c.ready
    c.client.fail = False
    c._down_until = 0.0
    assert c.check() and c.ready and describe(c)[0] == "ok"


def test_agent_runs_two_rounds_on_claude(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    cloud = cloud_with([reply(text("On it."), tool("toolu_1", "do_action", {"command": "tighten", "part": "bolt_4"}),
                              stop="tool_use"),
                        reply(text("Bolt 4 is tightened."))])
    brain = BrainLLM(cloud, lambda: None)
    rt.assistant.llm_fn = lambda: brain
    rt.assistant.ask("tighten bolt 4", "Varun", wait=True)
    ev = drain(rt)
    assert actions(ev) == [("tighten", "bolt_4", True)]
    done = [e for e in kinds(ev, "assistant") if e["state"] == "done"][-1]
    assert done["source"] == "cloud" and done["text"] == "On it. Bolt 4 is tightened."
    second = cloud.client.requests[1]["messages"]
    assert second[-2]["role"] == "assistant" and second[-2]["content"][1].id == "toolu_1"
    assert second[-1]["content"][0]["tool_use_id"] == "toolu_1"
    assert second[-1]["content"][0]["content"].startswith("Done")


def test_runtime_without_a_key_uses_the_local_model(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    rt = make_rt(tmp_path, monkeypatch)
    assert rt.cloud is not None and not rt.cloud.ready             # never verified: not used
    assert not rt.brain.ready                                       # (speech off here: no local model either)
    rt.assistant.ask("how does a jet engine work", "Varun", wait=True)
    done = [e for e in kinds(drain(rt), "assistant") if e["state"] == "done"][-1]
    assert done["source"] == "fallback" and done["text"]            # still answered, from the app's data


def test_without_novas_own_key_claude_is_not_tried(monkeypatch):
    import canvas_app.assistant.cloud as cloud
    monkeypatch.setattr(cloud, "nova_key", lambda: "")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "some-other-tools-key")
    c = cloud.CloudLLM()
    assert c.client is None and not c.ready and c.error == "no key set"


def test_nova_never_says_it_runs_offline():
    from canvas_app.assistant import chat
    src = open(chat.__file__, encoding="utf-8").read()
    assert "runs offline:" not in src and "never say you run offline" in src
