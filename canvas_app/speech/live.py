"""Live words while the user is still speaking, and the wake word ("Hey Nova").

Whisper only runs once an utterance has ended, so on its own the UI would show nothing until
~0.5-1 s after the user stops. This streams every microphone block through a small free-form
Vosk recogniser while speech is on and reports:
  * partial text about every 100 ms (live captions; the final words still come from Whisper),
  * the wake word as soon as it is heard (~0.1-0.3 s after "Nova" is said), so the UI can
    react before the sentence is over.

Measured on synthetic speech (Windows voices): the US-English small model found "Nova" in 6/6
wake phrases and fired on none of "I know...", "now we...", "the novel..."; the Indian-English
small model found it in 1/3, so the US model is preferred here (the Indian one stays first
for the fixed-grammar command recogniser). Cost: ~3-5 ms CPU per 32 ms block, speech only.
"""
from __future__ import annotations

import collections
import json
import queue
import re
import threading
from pathlib import Path
from typing import Callable, Deque, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIRS = ("vosk-model-small-en-us-0.15", "vosk-model-small-en-in-0.4")

WAKE_PREFIXES = ("hey", "hi", "ok", "okay", "hello", "yo")
LEAD_FILLERS = ("so", "um", "uh", "oh", "and", "well", "right", "excuse", "me", "a")


# How Whisper / Vosk sometimes write "Nova". Only accepted right after a call word ("hey noah"), so a
# sentence about someone called Noah does not wake the assistant.
# 12 Dec: also what the small Vosk model writes for an Indian-English "Nova" (a missed wake = no chime).
NAME_SOUNDALIKES = {"nova": ("noah", "nover", "novo", "novah", "nava", "noba", "nora", "no va", "noble", "novel",
                             "novak", "nove", "nobba", "no ah", "nolva", "novia", "nowa", "noa")}


# The call word and the name heard as ONE word (12 Dec log: the live spotter wrote "hanover" for "Hey
# Nova", Whisper "Hand over." at -27 dB). "hanover" is accepted at the start of any utterance (a rare
# word in room talk); "hand over" only as the whole utterance, so "hand over the phone" stays room talk.
MERGED_CALLS = {"nova": (("hanover",), ("hand over", "hanover"))}


def canonical_call(text: str, name: str = "nova") -> str:
    """'Hey Noah, inspect blade 7' -> 'Hey Nova, inspect blade 7' (only a call at the start)."""
    merged = MERGED_CALLS.get(name.lower())
    if merged:
        lead, whole = merged
        if re.fullmatch(r"\W*(?:%s)\W*" % "|".join(whole), text, re.I):
            return "Hey %s." % name.title()
        text = re.sub(r"^(\W*)(?:%s)\b" % "|".join(lead), lambda m: m.group(1) + "Hey " + name.title(),
                      text, count=1, flags=re.I)
    alts = NAME_SOUNDALIKES.get(name.lower(), ())
    if not alts:
        return text
    pat = re.compile(r"^(\W*(?:%s)\W+)(%s)\b" % ("|".join(WAKE_PREFIXES), "|".join(re.escape(a) for a in alts)), re.I)
    return pat.sub(lambda m: m.group(1) + name.title(), text, count=1)


def wake_word_in(text: str, name: str = "nova", within: int = 3) -> bool:
    """Is the assistant's name among the first few words ("hey nova", "nova, ...", "okay nova")?
    Later in a sentence it is a mention, not a call."""
    words = re.findall(r"[a-z']+", canonical_call(text, name).lower())[:within]
    if name.lower() not in words:
        return False
    # only call / filler words before it: "hey nova", "so, nova", not "I told Nova ..."
    return all(w in WAKE_PREFIXES or w in LEAD_FILLERS for w in words[:words.index(name.lower())])


def only_wake_phrase(text: str, name: str = "nova") -> bool:
    """The whole utterance is just the call ("Hey Nova", "Nova?"): wait for the request."""
    words = re.findall(r"[a-z']+", text.lower())
    rest = [w for w in words if w != name.lower() and w not in WAKE_PREFIXES]
    return bool(words) and name.lower() in words and not rest


class LiveTranscriber:
    """Feeds microphone blocks to a streaming Vosk recogniser while speech is on."""

    def __init__(self, on_partial: Callable[[str, float], None], on_wake: Callable[[str, float], None],
                 name: str = "nova", model_dir: Optional[Path] = None, preroll_blocks: int = 10,
                 partial_every: int = 3) -> None:
        from vosk import KaldiRecognizer, Model, SetLogLevel
        from canvas_app.speech.grammar import VOSK_LOCK
        self._vosk_lock = VOSK_LOCK
        SetLogLevel(-1)
        candidates = [Path(model_dir)] if model_dir else [PROJECT_ROOT / "models" / d for d in MODEL_DIRS]
        path = next((p for p in candidates if p.is_dir()), None)
        if path is None:
            raise FileNotFoundError("No Vosk model found in models/")
        self.model_path = path
        self._model = Model(str(path))
        self._Kaldi = KaldiRecognizer
        self.on_partial, self.on_wake, self.name = on_partial, on_wake, name.lower()
        self.partial_every = partial_every
        self._q: "queue.Queue[Optional[Tuple[np.ndarray, float, bool]]]" = queue.Queue(maxsize=600)
        self._pre: Deque[np.ndarray] = collections.deque(maxlen=preroll_blocks)
        self._peak = 0.0                    # loudest sample so far in this utterance (automatic gain)
        self._rec = None
        self._ready = None                  # next recogniser made in advance (creating one: ~100 ms)
        self._n = 0
        self._text = ""
        self._woke = False
        self._t0 = 0.0
        self.muted: Callable[[float], bool] = lambda t: False   # the app's own voice
        # judge(words so far) -> do they already form a whole command? Read by the segmenter to end
        # the utterance after a shorter pause (``complete``).
        self.judge: Callable[[str], bool] = lambda text: False
        self.complete = False
        self._thread = threading.Thread(target=self._loop, name="speech-live", daemon=True)
        self._thread.start()

    # called on the audio thread: never block
    def push(self, block: np.ndarray, t: float, in_speech: bool) -> None:
        if not in_speech:
            self.complete = False            # never carry the verdict into the next utterance
        try:
            self._q.put_nowait((np.asarray(block, np.float32).copy(), t, in_speech))
        except queue.Full:
            pass

    def close(self) -> None:
        self._q.put(None)

    def _pcm(self, block: np.ndarray) -> bytes:
        """Same automatic gain as the final recognition (quiet laptop mic), as 16-bit PCM."""
        self._peak = max(self._peak, float(np.max(np.abs(block))) if block.size else 0.0)
        gain = min(16.0, 0.5 / self._peak) if self._peak > 1e-6 else 1.0
        return (np.clip(block * max(1.0, gain), -1, 1) * 32767).astype(np.int16).tobytes()

    def _new_rec(self):
        with self._vosk_lock:
            rec = self._Kaldi(self._model, 16000)
            rec.SetWords(False)
        return rec

    def _loop(self) -> None:
        self._ready = self._new_rec()
        while True:
            item = self._q.get()
            if item is None:
                return
            block, t, in_speech = item
            if not in_speech:
                if self._rec is not None:            # utterance over: next one starts fresh
                    self._rec, self._text, self._woke = None, "", False
                    self.complete = False
                self._pre.append(block)
                if self._ready is None:
                    self._ready = self._new_rec()
                continue
            if self._rec is None:
                self._rec, self._ready = self._ready or self._new_rec(), None
                self._n, self._t0 = 0, t
                self._peak = max([float(np.max(np.abs(b))) for b in self._pre if b.size] + [float(np.max(np.abs(block)))])
                with self._vosk_lock:
                    for b in self._pre:
                        self._rec.AcceptWaveform(self._pcm(b))
                self._pre.clear()
            with self._vosk_lock:
                self._rec.AcceptWaveform(self._pcm(block))
            self._n += 1
            if self._n % self.partial_every:
                continue
            with self._vosk_lock:
                text = json.loads(self._rec.PartialResult()).get("partial", "").strip()
            if not text or text == self._text:
                continue
            self._text = text
            if self.muted(t):
                continue
            try:
                self.complete = bool(self.judge(text))
            except Exception:  # noqa: BLE001 - only shortens the pause
                self.complete = False
            try:
                self.on_partial(text, t)
                if not self._woke and wake_word_in(text, self.name):
                    self._woke = True
                    self.on_wake(text, t)
            except Exception:  # noqa: BLE001 - captions are optional
                pass
