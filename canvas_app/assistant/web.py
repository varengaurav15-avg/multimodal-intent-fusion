r"""Nova's window on the outside world (17 Dec): weather, news headlines and web search.

Only proper public services, no scraping:
- weather: Open-Meteo (free, no key): place name -> coordinates -> current weather + 3-day forecast.
- news: Google News RSS (free, no key): top headlines, or headlines about a topic.
- web search, first that works: Tavily (free plan, 1,000 searches a month; key NOVA_SEARCH_KEY, set with
  tools\set_search_key.bat), then Google Search grounding through the Gemini API with the Gemini key Nova
  already uses (NOVA_FREE2_KEY; a free key may have no search allowance: 429 on every model, measured 17 Dec),
  then a Google News search for the question (current events, scores, results). Free limits are per model,
  so a Gemini model at its limit is skipped until it resets.

Every call has short timeouts and never raises: on any failure the tool returns a "Failed: ..." line the
model turns into one plain sentence ("I can't reach the weather service right now"). What is sent: the
place, the topic or the question (names of enrolled people replaced, as for the cloud brain); never audio,
video or faces. Results are cached for a few minutes, which saves free quota on repeated questions.

Where is "here"? A place the user names or Nova remembers for them; else (runtime) the browser's location,
only after the user allows it in the browser's own permission prompt (kept for that visit, never saved); else
NOVA_CITY; else Nova asks which city. Never a guess (17 Dec: with "London" as an example in the tool
description, the model answered London's weather to a user in Bengaluru).
Settings (Windows user environment, optional): NOVA_CITY, NOVA_REGION = news edition (two-letter country,
default from the time zone).
"""
from __future__ import annotations

import logging
import threading
import time
import xml.etree.ElementTree as ET
from typing import Any, Callable, Dict, List, Optional, Tuple

from canvas_app.assistant.free_cloud import retry_after_s, user_env

log = logging.getLogger(__name__)

CONNECT_S, READ_S = 3.0, 8.0
CACHE_S = 900.0                       # 15 min: same question, same answer, no extra quota (kept warm, see runtime)
UA = "NovaMaintenanceAssistant/1.0 (python-httpx)"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
TAVILY_URL = "https://api.tavily.com/search"
SEARCH_MODELS = ("gemini-3-flash-preview", "gemini-2.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite",
                 "gemini-flash-latest")
MAX_RESULT_CHARS = 900

# WMO weather codes (Open-Meteo) -> plain words
WEATHER_CODES = {0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "fog",
                 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 56: "freezing drizzle",
                 57: "freezing drizzle", 61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain",
                 67: "freezing rain", 71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains",
                 80: "light showers", 81: "showers", 82: "heavy showers", 85: "snow showers",
                 86: "heavy snow showers", 95: "thunderstorm", 96: "thunderstorm with hail",
                 99: "thunderstorm with hail"}


def weather_words(code: Any) -> str:
    try:
        return WEATHER_CODES.get(int(code), "mixed weather")
    except (TypeError, ValueError):
        return "unknown weather"


def default_region() -> str:
    """News edition: NOVA_REGION, else from the laptop's time zone (UTC+5:30 = India), else US."""
    reg = user_env("NOVA_REGION").upper()
    if len(reg) == 2 and reg.isalpha():
        return reg
    offset = -(time.altzone if time.daylight and time.localtime().tm_isdst else time.timezone)
    return "IN" if offset == 19800 else "US"


def weather_text(place: str, geo: Dict[str, Any], data: Dict[str, Any]) -> str:
    """Open-Meteo JSON -> one model-facing line."""
    cur = data.get("current") or {}
    units = data.get("current_units") or {}
    name = ", ".join(x for x in (geo.get("name"), geo.get("admin1"), geo.get("country")) if x) or place
    parts = [f"Weather in {name} now ({str(cur.get('time', '')).replace('T', ' ')} local): "
             f"{weather_words(cur.get('weather_code'))}"]
    if cur.get("temperature_2m") is not None:
        parts.append(f"{cur['temperature_2m']}{units.get('temperature_2m', '°C')}")
    if cur.get("apparent_temperature") is not None:
        parts.append(f"feels like {cur['apparent_temperature']}{units.get('apparent_temperature', '°C')}")
    if cur.get("relative_humidity_2m") is not None:
        parts.append(f"humidity {cur['relative_humidity_2m']}%")
    if cur.get("wind_speed_10m") is not None:
        parts.append(f"wind {cur['wind_speed_10m']} {units.get('wind_speed_10m', 'km/h')}")
    out = ", ".join(parts) + "."
    daily = data.get("daily") or {}
    days = daily.get("time") or []
    for i, label in enumerate(("Today", "Tomorrow", "Day after")[:len(days)]):
        try:
            out += (f" {label}: {weather_words(daily['weather_code'][i])}, {daily['temperature_2m_min'][i]} to "
                    f"{daily['temperature_2m_max'][i]}°C, rain chance {daily['precipitation_probability_max'][i]}%.")
        except (KeyError, IndexError, TypeError):
            break
    return out


def parse_headlines(rss: str, n: int = 6) -> Optional[List[str]]:
    """Google News RSS -> up to n headline titles ("title - source"); None if unreadable."""
    if "<!DOCTYPE" in rss[:2000].upper() or "<!ENTITY" in rss.upper():
        return None                       # no entity tricks reach the parser
    try:
        root = ET.fromstring(rss)
    except ET.ParseError:
        return None
    titles = [(it.findtext("title") or "").strip() for it in root.iter("item")]
    return [t for t in titles if t][:n]


def headlines_text_of(titles: List[str], topic: str, region: str) -> str:
    """Headline titles -> one model-facing line."""
    if not titles:
        return f"Done: no news found about {topic}." if topic else "Done: no headlines right now."
    head = f"Latest headlines about {topic}" if topic else f"Top headlines ({region} edition)"
    return head + " (Google News): " + " | ".join(f"{i + 1}. {t}" for i, t in enumerate(titles))


def headlines_text(rss: str, topic: str, region: str, n: int = 6) -> str:
    """Google News RSS -> numbered headlines (title - source)."""
    titles = parse_headlines(rss, n)
    if titles is None:
        return "Failed: the news service sent something unreadable."
    return headlines_text_of(titles, topic, region)


def grounded_text(data: Dict[str, Any]) -> str:
    """Gemini generateContent (with Google Search) -> answer text + source sites."""
    try:
        cand = data["candidates"][0]
        text = " ".join(p.get("text", "") for p in cand["content"]["parts"]).strip()
    except (KeyError, IndexError, TypeError):
        return ""
    sites: List[str] = []
    for ch in (cand.get("groundingMetadata") or {}).get("groundingChunks") or []:
        title = ((ch or {}).get("web") or {}).get("title")
        if title and title not in sites:
            sites.append(title)
    text = " ".join(text.split())[:MAX_RESULT_CHARS]
    return text + (f" (Sources: {', '.join(sites[:3])}.)" if sites else "")


class WebTools:
    """weather / news / web_search for the agent. `http` is an httpx.Client-like object (tests pass a fake)."""

    def __init__(self, redact: Callable[[str], str] = lambda s: s, http: Any = None,
                 key: Optional[str] = None, search_key: Optional[str] = None) -> None:
        self.redact = redact
        self.key = user_env("NOVA_FREE2_KEY") if key is None else key
        self.search_key = user_env("NOVA_SEARCH_KEY") if search_key is None else search_key
        self._tavily_down = 0.0
        self.http = http
        self._cache: Dict[str, Tuple[float, str]] = {}
        self._spent: Dict[str, float] = {}          # search model -> monotonic time its free limit resets
        self._lock = threading.Lock()
        self.last_place = ""
        self._geo: Dict[str, Dict[str, Any]] = {}    # place name -> coordinates (places don't move)
        self._data: Dict[str, Tuple[float, Any]] = {}  # forecasts / headline lists as data (10 min)

    # ------------------------------------------------------------------ plumbing
    def _client(self) -> Any:
        if self.http is None:
            import httpx
            # connections kept open 2 min (default 5 s): a new secure connection costs ~0.3-1 s per host
            self.http = httpx.Client(timeout=httpx.Timeout(READ_S, connect=CONNECT_S),
                                     headers={"User-Agent": UA}, follow_redirects=True,
                                     limits=httpx.Limits(keepalive_expiry=120.0))
        return self.http

    WARM_URLS = ("https://geocoding-api.open-meteo.com/v1/search?name=London&count=1",
                 "https://api.open-meteo.com/v1/forecast?latitude=0&longitude=0&current=temperature_2m",
                 "https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en")

    def warm(self) -> None:
        """Open the connections before the first question (17 Dec: the first weather answer took 5 s, later
        ones ~1 s: loading the HTTP library and the first secure connections). Never raises."""
        try:
            c = self._client()
            for url in self.WARM_URLS:
                try:
                    c.get(url)
                except Exception:  # noqa: BLE001 - offline: nothing to warm
                    return
        except Exception:  # noqa: BLE001
            pass

    def warm_in_background(self) -> None:
        threading.Thread(target=self.warm, daemon=True, name="web-warm").start()

    def _cached(self, key: str) -> Optional[str]:
        with self._lock:
            hit = self._cache.get(key)
            return hit[1] if hit and time.monotonic() - hit[0] < CACHE_S else None

    def _keep(self, key: str, text: str) -> str:
        if not text.startswith("Failed"):
            with self._lock:
                self._cache[key] = (time.monotonic(), text)
        return text

    # ------------------------------------------------------------------ tools
    def weather_data(self, place: str = "", lat: Any = None, lon: Any = None,
                     label: str = "your location", fresh: bool = False) -> Tuple[Optional[Dict[str, Any]], str]:
        """({"place", "geo", "data"}, "") or (None, "Failed: ..."). Coordinates (the browser's location) or
        a place name; cached 10 min. Used by the weather tool and by the quick answer (quick.py)."""
        if lat is not None and lon is not None:
            key = f"w:{float(lat):.2f},{float(lon):.2f}"
            geo: Optional[Dict[str, Any]] = {"name": label, "latitude": round(float(lat), 3),
                                             "longitude": round(float(lon), 3)}
            place = label
        else:
            place = " ".join(str(place or "").split())[:80]
            if not place:
                return None, "Failed: no place given. Ask the user which city."
            key, geo = "w:" + place.lower(), None
        with self._lock:
            hit = self._data.get(key)
        if hit and not fresh and time.monotonic() - hit[0] < CACHE_S:
            return hit[1], ""
        try:
            c = self._client()
            if geo is None:
                geo = self._geo.get(place.lower())
                if geo is None:
                    r = c.get("https://geocoding-api.open-meteo.com/v1/search",
                              params={"name": place.split(",")[0].strip(), "count": 1, "language": "en"})
                    res = (r.json() or {}).get("results") or []
                    if not res:
                        return None, f"Failed: no place called {place} was found. Ask the user to say the city again."
                    geo = self._geo[place.lower()] = res[0]
                self.last_place = place
            r = c.get("https://api.open-meteo.com/v1/forecast", params={
                "latitude": geo["latitude"], "longitude": geo["longitude"], "timezone": "auto", "forecast_days": 3,
                "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max"})
            data = r.json()
            if r.status_code >= 400 or "current" not in data:
                return None, "Failed: the weather service is not answering right now."
        except Exception as exc:  # noqa: BLE001 - no internet, timeout, bad reply
            log.info("weather failed: %s", type(exc).__name__)
            return None, "Failed: the weather service can't be reached (no internet?)."
        out = {"place": place, "geo": geo, "data": data}
        with self._lock:
            self._data[key] = (time.monotonic(), out)
        return out, ""

    def weather_at(self, lat: float, lon: float, label: str = "your location") -> str:
        """Weather at coordinates (the browser's location, shared by the user)."""
        w, fail = self.weather_data(lat=lat, lon=lon, label=label)
        return weather_text(w["place"], w["geo"], w["data"]) if w else fail

    def weather(self, place: str = "") -> str:
        w, fail = self.weather_data(place)
        return weather_text(w["place"], w["geo"], w["data"]) if w else fail

    def headlines(self, topic: str = "") -> Tuple[Optional[List[str]], str]:
        """(headline titles, "") or (None, "Failed: ..."). Google News RSS, cached 10 min."""
        topic = self.redact(" ".join(str(topic or "").split())[:100])
        region = default_region()
        key = f"n:{region}:{topic.lower()}"
        with self._lock:
            hit = self._data.get(key)
        if hit and time.monotonic() - hit[0] < CACHE_S:
            return hit[1], ""
        params = {"hl": f"en-{region}", "gl": region, "ceid": f"{region}:en"}
        url = "https://news.google.com/rss"
        if topic:
            url += "/search"
            params["q"] = topic + " when:2d"
        try:
            r = self._client().get(url, params=params)
            if r.status_code >= 400:
                return None, "Failed: the news service is not answering right now."
            titles = parse_headlines(r.text)
        except Exception as exc:  # noqa: BLE001
            log.info("news failed: %s", type(exc).__name__)
            return None, "Failed: the news service can't be reached (no internet?)."
        if titles is None:
            return None, "Failed: the news service sent something unreadable."
        with self._lock:
            self._data[key] = (time.monotonic(), titles)
        return titles, ""

    def news(self, topic: str = "") -> str:
        titles, fail = self.headlines(topic)
        if titles is None:
            return fail
        topic = self.redact(" ".join(str(topic or "").split())[:100])
        return headlines_text_of(titles, topic, default_region())

    def web_search(self, query: str) -> str:
        query = self.redact(" ".join(str(query or "").split())[:300])
        if not query:
            return "Failed: nothing to search for."
        key = "s:" + query.lower()
        hit = self._cached(key)
        if hit:
            return hit
        for source in (self._tavily, self._gemini):
            try:
                text = source(query)
            except Exception as exc:  # noqa: BLE001 - no internet, timeout, bad reply: try the next
                log.info("web search (%s) failed: %s", source.__name__, type(exc).__name__)
                text = ""
            if text:
                return self._keep(key, "Web search result: " + text)
        news = self.news(query)                       # current events, scores, results: the headlines
        if not news.startswith(("Failed", "Done: no")):
            return self._keep(key, "Only news headlines were found for this (no full web search right now); answer "
                                   "from them if they answer the question, else from your own knowledge, marked "
                                   "as possibly out of date. " + news)
        return ("Failed: web search is not available right now. Say so in one sentence and answer from your own "
                "knowledge if you can, marked as possibly out of date.")

    def _tavily(self, query: str) -> str:
        if not self.search_key or time.monotonic() < self._tavily_down:
            return ""
        r = self._client().post(TAVILY_URL, json={"query": query, "max_results": 5, "include_answer": True,
                                                  "search_depth": "basic"},
                                headers={"Authorization": f"Bearer {self.search_key}"})
        if r.status_code >= 400:
            # 401 bad key, 429 / 432 plan limit: rest for an hour (a minute for anything else)
            self._tavily_down = time.monotonic() + (3600.0 if r.status_code in (401, 403, 429, 432) else 60.0)
            return ""
        data = r.json() or {}
        answer = " ".join(str(data.get("answer") or "").split())
        results = data.get("results") or []
        if not answer:
            answer = " ".join(" ".join(str(x.get("content", "")).split())[:300] for x in results[:2])
        sites = [str(x.get("title", "")).strip() for x in results[:3] if x.get("title")]
        if not answer:
            return ""
        return answer[:MAX_RESULT_CHARS] + (f" (Sources: {', '.join(sites)}.)" if sites else "")

    def _gemini(self, query: str) -> str:
        if not self.key:
            return ""
        body = {"contents": [{"role": "user", "parts": [{"text":
                f"Today is {time.strftime('%d %B %Y')}. Answer briefly and factually in at most 3 sentences, "
                f"using a web search: {query}"}]}],
                "tools": [{"google_search": {}}]}
        for model in SEARCH_MODELS:
            if time.monotonic() < self._spent.get(model, 0.0):
                continue
            r = self._client().post(GEMINI_URL.format(model=model), json=body, headers={"x-goog-api-key": self.key})
            if r.status_code == 429:
                headers = getattr(r, "headers", None) or {}
                self._spent[model] = time.monotonic() + retry_after_s(r.text, headers.get("retry-after", ""))
                continue
            if r.status_code in (400, 403, 404):          # model gone or search not allowed on it: next one
                self._spent[model] = time.monotonic() + 3600.0
                continue
            if r.status_code >= 400:
                continue
            try:
                text = grounded_text(r.json())
            except ValueError:
                text = ""
            if text:
                return text
        return ""

    def run(self, name: str, args: Dict[str, Any]) -> Optional[str]:
        """The runtime's dispatch: a result for a web tool, None for any other tool."""
        if name == "weather":
            return self.weather(args.get("place", ""))
        if name == "news":
            return self.news(args.get("topic", ""))
        if name == "web_search":
            return self.web_search(args.get("query", ""))
        return None


WEB_TOOL_NAMES = ("weather", "news", "web_search")


def web_tool_specs() -> List[Dict[str, Any]]:
    return [
        {"type": "function", "function": {
            "name": "weather",
            "description": "Current weather and the 3-day forecast for a place (live, from the internet).",
            "parameters": {"type": "object", "properties": {
                "place": {"type": "string", "description": "the city or town the user named, else the city you "
                                                           "remember for them, else EMPTY (never guess a city: the app "
                                                           "then asks the user to share their location)"}},
                "required": []}}},
        {"type": "function", "function": {
            "name": "news",
            "description": "Today's news headlines (live), optionally about one topic.",
            "parameters": {"type": "object", "properties": {
                "topic": {"type": "string", "description": "e.g. cricket, aviation, stock market; empty = top headlines"}},
                "required": []}}},
        {"type": "function", "function": {
            "name": "web_search",
            "description": ("Search the web for anything current or factual you are not sure of: scores, prices, "
                            "recent events, who is who now, opening hours, facts after your training."),
            "parameters": {"type": "object", "properties": {
                "query": {"type": "string", "description": "the question, in plain words"}},
                "required": ["query"]}}},
    ]
