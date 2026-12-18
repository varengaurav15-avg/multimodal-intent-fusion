"""Self-learning (17 Dec): the system gets better from its own use, on this laptop only.

- memory.py   Nova remembers what people tell it (per signed-in person; a guest's memories last one visit).
- words.py    misheard words: "say that again" followed by a clear repeat teaches a word substitution.
- harvest.py  gestures from use: acted-on gestures that were not undone become training clips; undone or
              refused ones become "none" examples. Hand landmarks only (never video), data/clips/auto_*.
- outcomes.py decisions with a known right answer (a chosen option, a yes, an undo) for the trust weights.
- nightly.py  every night: retrain the gesture model and the trust weights on what was collected, and put
              the new ones live only if they are at least as good on people they never saw.

All stored under data/ (never committed). `--no-learning` turns collection off.
"""
