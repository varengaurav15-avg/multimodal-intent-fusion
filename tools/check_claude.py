"""Check that Nova's cloud brain works (used by tools\\set_claude_key.bat). Never prints the key."""
import sys
import time

from canvas_app.assistant.cloud import CloudLLM, describe  # noqa: E402

c = CloudLLM()
if not c.check():
    print("NOT WORKING:", c.error or "no key")
    print("Nova will use the local model. Check the key (platform.claude.com -> API keys) and credits.")
    sys.exit(1)
t0 = time.perf_counter()
words = "".join(c.stream([{"role": "user", "content": "Say: Nova is online. Nothing else."}]))
print("Claude answered in %.1f s: %s" % (time.perf_counter() - t0, words.strip()))
print("OK:", describe(c)[1])
