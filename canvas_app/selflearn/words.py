"""Learning misheard words from repeats.

When a spoken command fails ("say that again", or no command found) and the same person says it again
within REPEAT_S and it works, the two transcripts usually differ by the misheard word: "titan bolt 4" then
"tighten bolt 4". Each one-to-one word swap where the new word is a command or part word and the old one is
not is counted; after MIN_COUNT times (MIN_COUNT_HIGH for words of risky commands) the swap is learned and
applied to every later transcript, like the built-in list (speech/understanding.py: MISHEARD).

Never learned: swaps onto words of the technician-only commands (sign-off, reset) or onto yes / no, swaps of
short or common words, and swaps that would change a word the system already understands.
"""
from __future__ import annotations

import difflib
import json
import os
import re
import threading
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

REPEAT_S = 12.0
MIN_COUNT = 3
MIN_COUNT_HIGH = 5
MAX_LEARNED = 60
COMMON = {"the", "a", "an", "and", "or", "to", "of", "in", "on", "it", "is", "this", "that", "please", "can",
          "you", "i", "me", "my", "now", "then", "just", "hey", "nova", "ok", "okay", "uh", "um", "so", "for",
          "with", "at", "be", "do", "go", "no", "yes", "not", "one", "two", "three", "four", "five", "six",
          "seven", "eight", "nine", "ten", "what", "how", "who", "why", "where", "when"}
NEVER_TARGET = {"yes", "no", "yeah", "nope", "sign", "signoff", "complete", "finish", "reset", "restart",
                "cancel", "confirm"}


def words_of(text: str) -> List[str]:
    return re.findall(r"[a-z]+|\d+", str(text).lower())


def swaps(bad: str, good: str) -> List[Tuple[str, str]]:
    """One-to-one word replacements turning the failed transcript into the working one."""
    a, b = words_of(bad), words_of(good)
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op == "replace" and i2 - i1 == j2 - j1:
            out += list(zip(a[i1:i2], b[j1:j2]))
    return out


class WordLearner:
    def __init__(self, vocab: Iterable[str], high_words: Iterable[str] = (), path: Optional[Path] = None,
                 apply: Optional[Callable[[Dict[str, str]], None]] = None) -> None:
        self.vocab: Set[str] = {w for w in vocab if w}
        self.high: Set[str] = set(high_words)
        self.path = Path(path) if path else None
        self.apply = apply                                 # called with the learned map after each change
        self.counts: Dict[str, int] = {}
        self.learned: Dict[str, str] = {}
        self._failed: Optional[Tuple[str, float, str]] = None   # (text, time, user)
        self._lock = threading.Lock()
        if self.path and self.path.is_file():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                self.counts = {str(k): int(v) for k, v in (raw.get("counts") or {}).items()}
                self.learned = {str(k): str(v) for k, v in (raw.get("learned") or {}).items()
                                if str(v) not in NEVER_TARGET}
            except (OSError, ValueError, AttributeError, TypeError):
                self.counts, self.learned = {}, {}
        if self.apply and self.learned:
            self.apply(dict(self.learned))

    def _save(self) -> None:
        if not self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"counts": self.counts, "learned": self.learned}, indent=1), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            pass

    def failed(self, text: str, t: float, user: str = "") -> None:
        if text and text.strip():
            self._failed = (text, t, user)

    def succeeded(self, text: str, t: float, user: str = "") -> List[Tuple[str, str]]:
        """A command worked. Returns swaps newly learned (for the log)."""
        prev, self._failed = self._failed, None
        if not prev or not text or t - prev[1] > REPEAT_S or prev[2] != user:
            return []
        new: List[Tuple[str, str]] = []
        with self._lock:
            for heard, meant in swaps(prev[0], text):
                if (heard == meant or meant not in self.vocab or meant in NEVER_TARGET or heard in self.vocab
                        or heard in COMMON or len(heard) < 3 or heard.isdigit() or meant.isdigit()
                        or heard in self.learned):
                    continue
                key = f"{heard}>{meant}"
                self.counts[key] = self.counts.get(key, 0) + 1
                need = MIN_COUNT_HIGH if meant in self.high else MIN_COUNT
                if self.counts[key] >= need and len(self.learned) < MAX_LEARNED:
                    self.learned[heard] = meant
                    new.append((heard, meant))
            self._save()
        if new and self.apply:
            self.apply(dict(self.learned))
        return new
