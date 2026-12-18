"""Quick answers: weather and news without a model call (17 Dec, "it's taking too long").

Live, a weather question took 10-15 s on the free cloud model: one round to pick the tool, the
look-up, then a second round over Nova's ~4k-token prompt just to read the forecast out. These
questions have a fixed shape, so the app answers them itself: spot the question, find the place or
topic, fetch, and say a sentence built here (~1-2 s). Anything less plain (two cities, "remind me
to check the weather", a part name) is left to the agent, and so is any look-up that fails.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from canvas_app.assistant.web import weather_words

MAX_WORDS = 16
WEATHER_RE = re.compile(r"\b(weather|forecast|umbrella|rain|raining|rainy|sunny|temperature (?:outside|today|tomorrow|in|at)"
                        r"|how (?:hot|cold|warm) is it)\b", re.I)
NEWS_RE = re.compile(r"\b(news|headlines)\b", re.I)
# not a plain look-up: later / memory / notes, a comparison, or more than one thing asked
NOT_QUICK_RE = re.compile(r"\b(remind|reminder|timer|remember|forget|note|notes|compare|versus|vs|and then|"
                          r"why|explain|write|summari[sz]e|week|weekend|monday|tuesday|wednesday|thursday|friday|"
                          r"saturday|sunday|yesterday|last)\b", re.I)
# words that end a place or topic, or mean "here"
STOP = {"today", "tomorrow", "tonight", "now", "right", "here", "there", "the", "this", "that", "my", "our", "your",
        "general", "morning", "evening", "afternoon", "night", "week", "weekend", "outside", "please", "like", "and",
        "or", "a", "an", "it", "me", "us", "nova", "degrees", "celsius", "fahrenheit", "day", "days", "next", "home",
        "work", "office", "workshop", "lab", "hangar", "is", "be", "going", "will", "what", "whats", "how", "hey",
        "give", "tell", "read", "show", "get", "with", "at", "in", "on", "for", "about", "of", "to", "do", "you", "i"}
TOPIC_STOP = STOP | {"latest", "top", "todays", "any", "some", "new", "recent", "current", "big", "main", "breaking"}
_WORD = r"[A-Za-z][\w'.\-]*"
_PLACE_AFTER = re.compile(rf"(?=\b(?:in|at|for)\s+({_WORD}(?:\s+{_WORD}){{0,2}}))", re.I)   # overlapping
_PLACE_BEFORE = re.compile(r"\b([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)(?:'s)?\s+(?:weather|forecast)\b")
_TOPIC_AFTER = re.compile(rf"\b(?:news|headlines)\s+(?:about|on|from|in|for|regarding|of)\s+(.+)", re.I)
_TOPIC_BEFORE = re.compile(rf"\b({_WORD}(?:\s+{_WORD})?)\s+(?:news|headlines)\b", re.I)
# a city kept in Nova's memory ("Lives in Bengaluru", "Based in Pune")
_MEMORY_CITY = re.compile(r"\b(?i:(?:live|lives|living|based|located|stays?|staying|works?)\s+(?:in|at)|from|city is)\s+"
                          r"([A-Z][\w'\-]+(?:\s+[A-Z][\w'\-]+)?)")


def _words(text: str) -> List[str]:
    return re.findall(r"[\w']+", text)


def kind(text: str) -> Optional[str]:
    """'weather', 'news' or None (not a plain look-up: the agent answers it)."""
    t = text or ""
    if len(_words(t)) > MAX_WORDS or NOT_QUICK_RE.search(t):
        return None
    w, n = bool(WEATHER_RE.search(t)), bool(NEWS_RE.search(t))
    if w == n:
        return None                       # neither, or both ("news and weather"): the agent
    if w and re.search(r"\b(and|or)\b", t, re.I):
        return None                       # "Delhi and Mumbai", "weather and should I...": the agent
    return "weather" if w else "news"


def _clean_place(raw: str) -> str:
    out = []
    for w in raw.split():
        w = w.strip(".,!?;:")
        if w.lower().removesuffix("'s") in STOP or w.lower() in STOP:
            break
        out.append(w)
    return " ".join(out)


def place_in(text: str) -> str:
    """The place a weather question names ("weather in New York today" -> "New York"), else ""."""
    for m in _PLACE_AFTER.finditer(text or ""):
        p = _clean_place(m.group(1))
        if p:
            return p
    m = _PLACE_BEFORE.search(text or "")
    if m and m.group(1).split()[0].lower() not in STOP:
        return _clean_place(m.group(1))
    return ""


def remembered_city(memory_facts: str) -> str:
    m = _MEMORY_CITY.search(memory_facts or "")
    return m.group(1) if m else ""


def day_of(text: str) -> int:
    t = (text or "").lower()
    if "day after tomorrow" in t:
        return 2
    return 1 if "tomorrow" in t else 0


def topic_in(text: str) -> str:
    """The topic of a news question ("news about cricket" -> "cricket", "tech news" -> "tech"), else ""."""
    m = _TOPIC_AFTER.search(text or "")
    if m:
        words = []
        for w in m.group(1).split():
            w = w.strip(".,!?;:")
            if w.lower() in ("today", "please", "now", "right", "nova", "this", "lately", "recently"):
                break
            words.append(w)
        return " ".join(words)[:60]
    m = _TOPIC_BEFORE.search(text or "")
    if m:
        words = [w for w in m.group(1).split()
                 if w.lower().removesuffix("'s") not in TOPIC_STOP and w.lower() not in TOPIC_STOP]
        return " ".join(words)[:60]
    return ""


def _deg(x: Any) -> str:
    return str(int(round(float(x))))


def spoken_weather(w: Dict[str, Any], day: int = 0) -> str:
    """The forecast in two short spoken sentences. w = WebTools.weather_data() result."""
    geo, data = w.get("geo") or {}, w.get("data") or {}
    name = geo.get("name") or w.get("place") or ""
    here = not name or name == "your location"
    cur, daily = data.get("current") or {}, data.get("daily") or {}

    def day_part(i: int) -> Optional[Dict[str, Any]]:
        try:
            return {"words": weather_words(daily["weather_code"][i]), "lo": _deg(daily["temperature_2m_min"][i]),
                    "hi": _deg(daily["temperature_2m_max"][i]), "rain": int(daily["precipitation_probability_max"][i] or 0)}
        except (KeyError, IndexError, TypeError, ValueError):
            return None

    if day > 0:
        d = day_part(day)
        if d is None:
            return ""
        when = "Tomorrow" if day == 1 else "The day after tomorrow"
        where = "here" if here else f"in {name}"
        out = f"{when} {where}: {d['words']}, {d['lo']} to {d['hi']} degrees, {d['rain']}% chance of rain."
        return out + (" Take an umbrella." if d["rain"] >= 60 else "")
    if cur.get("temperature_2m") is None:
        return ""
    lead = "Here it's" if here else f"In {name} it's"
    out = f"{lead} {_deg(cur['temperature_2m'])} degrees and {weather_words(cur.get('weather_code'))} right now"
    if cur.get("apparent_temperature") is not None and abs(float(cur["apparent_temperature"]) - float(cur["temperature_2m"])) >= 2:
        out += f", feels like {_deg(cur['apparent_temperature'])}"
    out += "."
    d = day_part(0)
    if d:
        out += f" Today {d['lo']} to {d['hi']} degrees, {d['rain']}% chance of rain."
        if d["rain"] >= 60:
            out += " Take an umbrella."
    return out


def spoken_news(titles: List[str], topic: str = "", n: int = 3) -> str:
    """Three headlines, read out without their sources."""
    clean = []
    for t in titles:
        t = t.rsplit(" - ", 1)[0].strip() if " - " in t else t.strip()
        if t:
            clean.append(t if t[-1] in ".?!" else t + ".")
    if not clean:
        return ""
    head = f"Latest on {topic}." if topic else "Here are the top headlines."
    ords = ("One", "Two", "Three", "Four", "Five")
    return head + " " + " ".join(f"{ords[i]}: {t}" for i, t in enumerate(clean[:n]))
