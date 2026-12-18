"""Nova never crashes, never goes silent, and doesn't brush questions off with "I don't know" (13 Dec)."""
from canvas_app.assistant.chat import SYSTEM_PROMPT
from canvas_app.maintenance.scenario import WorkOrder
from canvas_app.server.runtime import offline_answer
from canvas_app.speech.llm import tool_args
from tests.test_agent import actions, agent
from tests.test_runtime import drain, kinds, make_rt


def done_event(ev):
    return [e for e in kinds(ev, "assistant") if e["state"] == "done"][-1]


class BrokenLLM:
    """A model that fails: before saying anything, or part-way through a round."""
    ready = True

    def __init__(self, rounds, fail_at_round):
        self.rounds, self.fail_at, self.n = list(rounds), fail_at_round, 0

    def stream_tools(self, messages, tools, **kw):
        self.n += 1
        items = self.rounds.pop(0) if self.rounds else []
        for item in items:
            yield item
        if self.n == self.fail_at:
            raise ConnectionError("Ollama went away")

    def stream(self, messages, **kw):
        yield "Jet engines suck air in, squeeze it, burn fuel in it and blow it out the back. "
        raise TimeoutError("read timed out")


def test_tool_args_never_raise():
    assert tool_args({"part": "bolt_4"}) == {"part": "bolt_4"}
    assert tool_args('{"part": "bolt_4"}') == {"part": "bolt_4"}
    assert tool_args('{"part": "bolt_4"') == {}          # broken JSON from a small model
    assert tool_args("[1, 2]") == {} and tool_args(None) == {} and tool_args(42) == {}


def test_model_down_before_speaking_gives_a_useful_fallback(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    llm = BrokenLLM([], fail_at_round=1)
    rt.assistant.llm_fn = lambda: llm
    rt.assistant.ask("what is the part number of fan case bolt 9", "Varun", wait=True)
    d = done_event(drain(rt))
    assert d["source"] == "fallback" and "TF1-" in d["text"]          # answered from the part data


def test_model_failing_after_an_action_keeps_what_was_done(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    llm = BrokenLLM([[("tool", "do_action", {"command": "tighten", "part": "bolt_4"})]], fail_at_round=2)
    rt.assistant.llm_fn = lambda: llm
    rt.assistant.ask("tighten bolt 4", "Varun", wait=True)
    ev = drain(rt)
    assert actions(ev) == [("tighten", "bolt_4", True)]
    d = done_event(ev)
    assert d["source"] == "llm" and "bolt 4" in d["text"].lower() and "can't" not in d["text"].lower()


def test_stream_cut_off_keeps_the_sentence_already_said(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    llm = BrokenLLM([], fail_at_round=0)
    rt.assistant.llm_fn = lambda: llm
    rt.assistant.tools = None                      # talk-only mode uses stream()
    monkeypatch.setattr(type(rt.assistant), "agent_mode", property(lambda self: False))
    rt.assistant.ask("how does a jet engine work", "Varun", wait=True)
    d = done_event(drain(rt))
    assert d["source"] == "llm" and d["text"].startswith("Jet engines suck air in")


def test_a_crashing_tool_is_reported_not_raised(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    agent(rt, [[("tool", "part_info", {"part": "bolt_4"})], [("text", "Sorry, that look-up failed.")]])

    def boom(*a, **k):
        raise RuntimeError("db locked")
    rt.assistant.tool_runner = boom
    rt.assistant.ask("look up bolt 4", "Varun", wait=True)
    d = done_event(drain(rt))
    assert d["text"] == "Sorry, that look-up failed." and d["actions"][0].endswith("Failed: db locked")


def test_prompt_never_asks_for_a_bare_i_dont_know():
    p = SYSTEM_PROMPT.lower()
    assert "say you don't know" not in p and 'bare "i don\'t know"' in p
    assert "never invent part numbers" in p and "confidently" in p


def test_offline_answers_come_from_the_app_data():
    w = WorkOrder()
    st, step = w.state(), w.current_step()
    assert "Hey Nova" in offline_answer("help", st, step, None)
    assert "TF1-" in offline_answer("part number of bolt 9", st, step, "bolt_9")
    assert offline_answer("what time is it", st, step, None).startswith("It's ")
    other = offline_answer("what is the meaning of life", st, step, None)
    assert "3 faults still open" in other and "don't know" not in other.lower()
