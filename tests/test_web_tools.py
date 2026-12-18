"""Nova's live outside information (assistant/web.py): weather, news, web search. No network: a fake client."""
from canvas_app.assistant import web
from canvas_app.assistant.chat import READ_ONLY_TOOLS
from canvas_app.assistant.web import WebTools, web_tool_specs


class Resp:
    def __init__(self, status=200, data=None, text="", headers=None):
        self.status_code, self._data, self.text, self.headers = status, data, text, headers or {}

    def json(self):
        if self._data is None:
            raise ValueError("no json")
        return self._data


class FakeHTTP:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def _hit(self, url, **kw):
        self.calls.append((url, kw))
        for part, reply in self.routes:
            if part in url:
                return reply(url, kw) if callable(reply) else reply
        raise ConnectionError("offline")

    def get(self, url, **kw):
        return self._hit(url, **kw)

    def post(self, url, **kw):
        return self._hit(url, **kw)


GEO = Resp(data={"results": [{"name": "Bengaluru", "admin1": "Karnataka", "country": "India",
                              "latitude": 12.97, "longitude": 77.59}]})
FORECAST = Resp(data={"current": {"time": "2026-12-17T14:30", "temperature_2m": 29.3, "apparent_temperature": 30.1,
                                  "relative_humidity_2m": 41, "weather_code": 1, "wind_speed_10m": 10.2},
                      "current_units": {"temperature_2m": "°C", "apparent_temperature": "°C", "wind_speed_10m": "km/h"},
                      "daily": {"time": ["2026-12-17", "2026-12-18"], "weather_code": [1, 61],
                                "temperature_2m_min": [17, 18], "temperature_2m_max": [29, 27],
                                "precipitation_probability_max": [5, 60]}})
RSS = ("<?xml version='1.0'?><rss><channel><item><title>Big match tonight - Sports Daily</title></item>"
       "<item><title>Markets rise - Money Times</title></item></channel></rss>")


def test_weather_names_place_conditions_and_forecast_and_is_cached():
    http = FakeHTTP([("geocoding", GEO), ("forecast", FORECAST)])
    w = WebTools(http=http, key="")
    out = w.weather("Bengaluru")
    assert "Bengaluru, Karnataka, India" in out and "mainly clear" in out and "29.3°C" in out
    assert "Tomorrow: light rain" in out and "rain chance 60%" in out
    n = len(http.calls)
    assert w.weather("bengaluru") == out and len(http.calls) == n          # cached: no second call
    assert w.weather("").startswith("Failed")          # no city named: never the last one (runtime asks for location)
    at = w.weather_at(12.97, 77.59)
    assert "your location" in at and "mainly clear" in at


def test_weather_without_a_place_asks_which_city():
    out = WebTools(http=FakeHTTP([]), key="").weather("")
    assert out.startswith("Failed") and "which city" in out
    spec = [t for t in web_tool_specs() if t["function"]["name"] == "weather"][0]
    assert "London" not in str(spec) and "never guess" in str(spec)      # no example city to copy


def test_weather_here_asks_the_browser_and_respects_a_no(monkeypatch):
    import threading
    import time
    from canvas_app.server.runtime import Runtime, RuntimeOptions
    import canvas_app.assistant.free_cloud as fc
    monkeypatch.setattr(fc, "user_env", lambda name: "")
    rt = Runtime(RuntimeOptions(camera=False, speech=False, log=False, cloud=False))
    calls = []
    fake = SimpleWeb(calls)
    asked = []
    orig = rt.emit
    rt.emit = lambda t, **p: (asked.append(t), orig(t, **p))[1]
    threading.Timer(0.2, lambda: rt.set_location(12.97, 77.59)).start()
    assert rt._weather_here(fake) == "weather at 12.97,77.59"
    assert "location_request" in asked
    asked.clear()
    assert rt._weather_here(fake) == "weather at 12.97,77.59" and not asked    # asked once per visit
    rt.forget_visitor()                                                         # next visitor: ask again
    rt.LOCATION_WAIT_S = 0.3
    t0 = time.perf_counter()
    rt.set_location(denied=True)
    assert "Ask which city" in rt._weather_here(fake) and time.perf_counter() - t0 < 0.2   # a no: not asked again


class SimpleWeb:
    def __init__(self, calls):
        self.calls = calls

    def weather_at(self, lat, lon, label="your location"):
        return f"weather at {lat},{lon}"

    def weather(self, place):
        return f"weather in {place}"


def test_weather_offline_or_unknown_place_never_raises():
    assert WebTools(http=FakeHTTP([]), key="").weather("Paris").startswith("Failed")
    none = FakeHTTP([("geocoding", Resp(data={"results": []}))])
    assert "no place called Atlantis" in WebTools(http=none, key="").weather("Atlantis")


def test_news_reads_headlines_and_topic_search(monkeypatch):
    monkeypatch.setattr(web, "default_region", lambda: "IN")
    http = FakeHTTP([("news.google.com", Resp(text=RSS))])
    w = WebTools(http=http, key="")
    top = w.news("")
    assert top.startswith("Top headlines (IN edition)") and "1. Big match tonight" in top and "2. Markets rise" in top
    about = w.news("cricket")
    assert "about cricket" in about and http.calls[-1][0].endswith("/rss/search")
    assert "cricket" in http.calls[-1][1]["params"]["q"]


def test_news_refuses_xml_with_entities():
    evil = '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><rss><channel><item><title>&a;</title></item></channel></rss>'
    assert web.headlines_text(evil, "", "IN").startswith("Failed")


def test_web_search_uses_google_grounding_and_rotates_past_spent_models():
    answer = {"candidates": [{"content": {"parts": [{"text": "Team A won the final by 3 runs."}]},
                              "groundingMetadata": {"groundingChunks": [{"web": {"title": "sports.example"}}]}}]}
    seen = []

    def gemini(url, kw):
        seen.append(url)
        if "gemini-3-flash-preview" in url:
            return Resp(429, data={}, text='{"error": "quota", "retryDelay": "50s"}')
        assert kw["json"]["tools"] == [{"google_search": {}}]
        return Resp(data=answer)

    w = WebTools(http=FakeHTTP([("generativelanguage", gemini)]), key="k", search_key="",
                 redact=lambda s: s.replace("Varun", "the technician"))
    out = w.web_search("who won the final, Varun asks")
    assert out == "Web search result: Team A won the final by 3 runs. (Sources: sports.example.)"
    assert "gemini-2.5-flash" in seen[-1] and len(seen) == 2
    w._cache.clear()
    w.web_search("again")
    assert "gemini-3-flash-preview" not in seen[-1]                       # still at its limit: skipped


def test_tavily_answers_first_when_its_key_is_set():
    tav = Resp(data={"answer": "It is 29 degrees.", "results": [{"title": "Weather site", "content": "x"}]})
    http = FakeHTTP([("api.tavily.com", tav)])
    w = WebTools(http=http, key="k", search_key="tvly-x")
    assert w.web_search("q") == "Web search result: It is 29 degrees. (Sources: Weather site.)"
    assert http.calls[0][1]["headers"]["Authorization"] == "Bearer tvly-x" and len(http.calls) == 1


def test_web_search_falls_back_to_news_then_says_it_is_unavailable(monkeypatch):
    monkeypatch.setattr(web, "default_region", lambda: "IN")
    spent = Resp(429, data={}, text="per day")
    w = WebTools(http=FakeHTTP([("api.tavily.com", Resp(432, data={})), ("generativelanguage", spent),
                                ("news.google.com", Resp(text=RSS))]), key="k", search_key="tvly-x")
    out = w.web_search("big match result")
    assert "Only news headlines" in out and "1. Big match tonight" in out
    offline = WebTools(http=FakeHTTP([]), key="", search_key="")
    assert offline.web_search("x").startswith("Failed: web search is not available")


def test_web_tools_are_offered_to_questions_and_dispatched_by_name():
    names = [t["function"]["name"] for t in web_tool_specs()]
    assert names == ["weather", "news", "web_search"]
    assert all(n in READ_ONLY_TOOLS for n in names)                       # "what's the weather?" is a question
    assert WebTools(http=FakeHTTP([]), key="").run("do_action", {}) is None
