"""Check that Nova's free cloud brain works (used by tools\\set_free_key.bat). Never prints the key."""
import sys
import time

from canvas_app.assistant.free_cloud import FreeCloudLLM

c = FreeCloudLLM(slot=sys.argv[1] if len(sys.argv) > 1 else "")
if not c.check():
    print("NOT WORKING:", c.error or "no key")
    print("Nova will use the local model. Check the key on the provider's API keys page.")
    sys.exit(1)
t0 = time.perf_counter()
words = "".join(c.stream([{"role": "user", "content": "Say: Nova is online. Nothing else."}]))
print("%s: model %s answered in %.1f s: %s" % (c.label, c.model, time.perf_counter() - t0, words.strip()))
print("OK: free cloud brain ready (%s)" % c.url)
