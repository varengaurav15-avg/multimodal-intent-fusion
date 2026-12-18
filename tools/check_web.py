"""Check Nova's live outside information: weather, news and web search (used by tools\\set_search_key.bat).
Never prints a key."""
import time

from canvas_app.assistant.free_cloud import user_env
from canvas_app.assistant.web import WebTools

w = WebTools()
city = user_env("NOVA_CITY") or "London"
ok = True
for name, args in (("weather", {"place": city}), ("news", {}), ("web_search", {"query": "what is the tallest building in the world"})):
    t0 = time.perf_counter()
    out = w.run(name, args) or ""
    good = not out.startswith("Failed")
    ok = ok and good
    print("%-10s %s %.1f s  %s" % (name, "OK  " if good else "FAIL", time.perf_counter() - t0, out[:160]))
full = w.search_key and "Web search result" in (w._cached("s:what is the tallest building in the world") or "")
print("Full web search (Tavily):", "working" if full else ("key set but not answering" if w.search_key else "no key set (news fallback only)"))
raise SystemExit(0 if ok else 1)
