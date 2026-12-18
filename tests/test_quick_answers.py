"""Faster answers (17 Dec): weather and news answered by the app itself, and a short prompt for
questions that are not about the engine or the job."""
from canvas_app.assistant import quick
from canvas_app.assistant.chat import GENERAL_PROMPT, GENERAL_TOOLS
from tests.test_agent import ToolLLM
from tests.test_runtime import drain, kinds, make_rt

FORECAST = {"current": {"temperature_2m": 24.4, "apparent_temperature": 27.1, "weather_code": 2},
            "daily": {"weather_code": [2, 61], "temperature_2m_min": [18.2, 17.6], "temperature_2m_max": [29.0, 26.4],
                      "precipitation_probability_max": [10, 70]}}


def test_quick_spots_plain_weather_and_news_questions_only():
    assert quick.kind("Hey Nova, what's the weather like today?") == "weather"
    assert quick.kind("Will it rain tomorrow?") == "weather"
    assert quick.kind("What's the latest news?") == "news"
    for t in ("remind me in 10 minutes to check the weather", "weather in Delhi and Mumbai",
              "what's the weather this weekend", "news and weather please", "remember I like rainy weather",
              "inspect fan blade 7"):
        assert quick.kind(t) is None, t


def test_quick_finds_the_place_day_and_topic():
    assert quick.place_in("How's the weather in New York right now?") == "New York"
    assert quick.place_in("weather in bangalore") == "bangalore"
    assert quick.place_in("Bangalore weather?") == "Bangalore"
    assert quick.place_in("What's the weather like at home today") == ""
    assert quick.place_in("Is it going to rain here?") == ""
    assert quick.day_of("Will it rain tomorrow?") == 1 and quick.day_of("weather now") == 0
    assert quick.topic_in("Any news about cricket today?") == "cricket"
    assert quick.topic_in("Give me sports news") == "sports"
    assert quick.topic_in("What's the latest news?") == ""
    assert quick.remembered_city("You remember about Varun: Lives in Bengaluru (2026-12-17).") == "Bengaluru"


def test_spoken_weather_and_news_are_short_and_plain():
    w = {"place": "Bengaluru", "geo": {"name": "Bengaluru"}, "data": FORECAST}
    assert quick.spoken_weather(w) == ("In Bengaluru it's 24 degrees and partly cloudy right now, feels like 27. "
                                       "Today 18 to 29 degrees, 10% chance of rain.")
    tom = quick.spoken_weather({"geo": {"name": "your location"}, "data": FORECAST}, day=1)
    assert tom.startswith("Tomorrow here: light rain, 18 to 26 degrees, 70% chance") and "umbrella" in tom
    news = quick.spoken_news(["Big match tonight - Sports Daily", "Rates unchanged - Money Times", "Third", "Fourth"])
    assert news == "Here are the top headlines. One: Big match tonight. Two: Rates unchanged. Three: Third."


class QuickWeb:
    def __init__(self):
        self.calls = []

    def weather_data(self, place="", lat=None, lon=None, label="your location"):
        self.calls.append(("weather", place, lat, lon))
        geo = {"name": place or label}
        return {"place": place or label, "geo": geo, "data": FORECAST}, ""

    def headlines(self, topic=""):
        self.calls.append(("news", topic))
        return ["Headline one - Src", "Headline two - Src"], ""


def answers(rt):
    return [e for e in kinds(drain(rt), "assistant") if e["state"] in ("partial", "done")]


def test_weather_is_answered_without_the_model(tmp_path, monkeypatch):
    import canvas_app.assistant.free_cloud as fc
    monkeypatch.setattr(fc, "user_env", lambda name: "")
    rt = make_rt(tmp_path, monkeypatch)
    rt.web = QuickWeb()
    llm = ToolLLM([])
    rt.assistant.llm_fn = lambda: llm
    fn = rt._quick_for("What's the weather in Pune?")
    assert fn is not None
    rt.assistant.ask("What's the weather in Pune?", "Varun", wait=True, quick=fn)
    ev = answers(rt)
    assert not llm.seen                                     # no model call at all
    assert ev[-1]["source"] == "web" and ev[-1]["text"].startswith("In Pune it's 24 degrees")
    assert rt._quick_for("What's the temperature of EGT probe 2?") is None     # the engine: not the outside world
    assert rt._quick_for("tighten bolt 4") is None


def test_weather_here_uses_location_then_memory_then_asks(tmp_path, monkeypatch):
    import canvas_app.assistant.free_cloud as fc
    monkeypatch.setattr(fc, "user_env", lambda name: "")
    rt = make_rt(tmp_path, monkeypatch)
    web = rt.web = QuickWeb()
    rt.QUICK_LOCATION_WAIT_S = 0.05
    out = rt._quick_weather(web, "what's the weather like")
    assert "allow location" in out and rt._weather_waiting is not None       # asked, never blocked
    rt.set_location(denied=True)
    rt.memory.remember(rt.user.id, "Lives in Bengaluru")
    assert rt._quick_weather(web, "what's the weather like").startswith("In Bengaluru")
    rt._location_denied = False
    rt.set_location(12.97, 77.59)
    assert rt._quick_weather(web, "will it rain tomorrow").startswith("Tomorrow here")
    assert web.calls[-1] == ("weather", "", 12.97, 77.59)


def test_news_quick_and_failed_lookup_falls_back_to_the_model(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    rt.web = QuickWeb()
    assert rt._quick_news(rt.web, "any news about cricket").startswith("Latest on cricket. One: Headline one.")
    llm = ToolLLM([[("text", "I couldn't reach the weather service.")]])
    rt.assistant.llm_fn = lambda: llm
    rt.assistant.ask("weather in Atlantis", "Varun", wait=True, quick=lambda: None)
    assert llm.seen and answers(rt)[-1]["source"] != "web"


def test_general_questions_get_the_short_prompt_and_no_engine_tools(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    assert rt._is_general("Who wrote Hamlet?")
    assert not rt._is_general("what should I do next")
    assert not rt._is_general("how does this work")
    assert not rt._is_general("inspect fan blade 7")
    assert not rt._is_general("why is probe 2 hot")
    seen_tools = []

    class Spy(ToolLLM):
        def stream_tools(self, messages, tools, **kw):
            seen_tools.append([t["function"]["name"] for t in tools])
            return super().stream_tools(messages, tools, **kw)

    llm = Spy([[("text", "Shakespeare wrote it.")]])
    rt.assistant.llm_fn = lambda: llm
    rt.assistant.ask("Who wrote Hamlet?", "Varun", wait=True)
    system = llm.seen[0][0]["content"]
    assert system.startswith(GENERAL_PROMPT.split("{name}")[0]) and "Procedure steps" not in system
    assert seen_tools[0] and set(seen_tools[0]) <= set(GENERAL_TOOLS)
    llm2 = Spy([[("text", "Next is the torque check.")]])
    rt.assistant.llm_fn = lambda: llm2
    rt.assistant.ask("what should I do next", "Varun", wait=True)
    assert "Procedure steps" in llm2.seen[0][0]["content"]                   # the job: the full prompt


def test_warming_the_web_connections_never_raises_and_stops_when_offline():
    from canvas_app.assistant.web import WebTools

    class Offline:
        def __init__(self):
            self.n = 0

        def get(self, url, **kw):
            self.n += 1
            raise OSError("no internet")

    http = Offline()
    WebTools(http=http, key="").warm()
    assert http.n == 1                   # offline: gives up after the first try


def test_vague_orders_keep_the_full_prompt_and_engine_tools(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    for t in ("sort it out", "handle that for me", "take care of it", "carry on"):
        assert not rt._is_general(t), t
    for t in ("Who wrote Hamlet?", "how far is the moon", "tell me a joke", "hey nova, what's the capital of France"):
        assert rt._is_general(t), t
