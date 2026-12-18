"""One microphone stream shared by every speech component.

AudioHub opens the mic once (16 kHz mono) and hands each block to subscribers:
  * the Vosk grammar recogniser (fast, fixed words, safety net),
  * the utterance segmenter, which cuts speech into utterances for Whisper,
  * the noise meter, whose level (SNR) lowers the trust in speech in a noisy room.

Every block carries its capture time in perf_counter seconds, so word timestamps line up
with the hand-pointing history ("delete *this*").
"""
from __future__ import annotations

import collections
import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable, Deque, List, Optional, Tuple

import numpy as np

SAMPLE_RATE = 16000
BLOCK = 512                    # 32 ms


def rms_db(block: np.ndarray) -> float:
    r = float(np.sqrt(np.mean(np.square(block, dtype=np.float64)) + 1e-12))
    return 20.0 * np.log10(r + 1e-9)


class NoiseMeter:
    """Tracks the background noise floor (dBFS) and the current SNR of speech."""

    def __init__(self, window_s: float = 6.0) -> None:
        n = int(window_s * SAMPLE_RATE / BLOCK)
        self.levels: Deque[float] = collections.deque(maxlen=n)
        self.speech_levels: Deque[float] = collections.deque(maxlen=n)
        self.floor_db = -60.0

    def update(self, level_db: float, is_speech: bool) -> None:
        self.levels.append(level_db)
        if is_speech:
            self.speech_levels.append(level_db)
        if len(self.levels) >= 10:
            self.floor_db = float(np.percentile(self.levels, 20))

    @property
    def snr_db(self) -> Optional[float]:
        if not self.speech_levels:
            return None
        return float(np.median(self.speech_levels)) - self.floor_db


@dataclass
class Utterance:
    audio: np.ndarray            # float32, 16 kHz
    t_start: float               # perf_counter of the first sample
    t_end: float
    peak_db: float


class UtteranceSegmenter:
    """Energy VAD with an adaptive threshold: speech starts when the level is `margin_db` above the
    noise floor (and above `min_level_db`), and continues while it stays `keep_db` lower than that
    (hysteresis). Without the lower "keep" threshold a quiet voice close to the threshold dipped
    below it between words and every sentence was cut into fragments ("the there", "tighten").

    Includes 300 ms pre-roll so the first word is not clipped, 450 ms hang-over so short
    pauses do not split a command, and a 12 s cap. When ``early_end()`` says the words so far
    already form a whole command ("inspect blade 7", "yes"; judged on the live partial words),
    only ``fast_hangover_s`` of silence is waited for: the answer starts ~150 ms sooner, the way
    phone assistants end a turn on meaning, not only on silence.
    """

    def __init__(self, on_utterance: Callable[[Utterance], None], meter: NoiseMeter,
                 margin_db: float = 9.0, min_speech_s: float = 0.25, hangover_s: float = 0.45,
                 preroll_s: float = 0.3, max_s: float = 12.0, keep_db: float = 5.0,
                 min_level_db: float = -56.0, fast_hangover_s: float = 0.3) -> None:
        self.on_utterance = on_utterance
        self.early_end: Callable[[], bool] = lambda: False
        self.meter = meter
        self.margin_db = margin_db
        self.keep_db = keep_db
        self.min_level_db = min_level_db
        self.min_blocks = int(min_speech_s * SAMPLE_RATE / BLOCK)
        self.hang_blocks = int(hangover_s * SAMPLE_RATE / BLOCK)
        self.fast_hang_blocks = min(self.hang_blocks, int(fast_hangover_s * SAMPLE_RATE / BLOCK))
        self.max_blocks = int(max_s * SAMPLE_RATE / BLOCK)
        self.pre: Deque[Tuple[np.ndarray, float]] = collections.deque(maxlen=int(preroll_s * SAMPLE_RATE / BLOCK))
        self.active: List[Tuple[np.ndarray, float]] = []
        self.voiced = 0
        self.silent = 0
        self.peak = -120.0
        self.in_speech = False

    def push(self, block: np.ndarray, t: float) -> bool:
        level = rms_db(block)
        start_thr = max(self.meter.floor_db + self.margin_db, self.min_level_db)
        keep_thr = max(start_thr - self.keep_db, self.meter.floor_db + 3.0)
        speech = level > (keep_thr if self.in_speech else start_thr)
        self.meter.update(level, speech and self.in_speech)
        if not self.in_speech:
            self.pre.append((block, t))
            if speech:
                self.voiced += 1
                if self.voiced >= 2:
                    self.in_speech = True
                    self.active = list(self.pre)
                    self.silent = 0
                    self.peak = level
            else:
                self.voiced = 0
            return self.in_speech
        self.active.append((block, t))
        self.peak = max(self.peak, level)
        self.silent = 0 if speech else self.silent + 1
        if speech:
            self.voiced += 1
        if (self.silent >= self.hang_blocks or len(self.active) >= self.max_blocks
                or (self.silent >= self.fast_hang_blocks and self._early_end())):
            self._finish()
        return self.in_speech

    def _early_end(self) -> bool:
        try:
            return bool(self.early_end())
        except Exception:  # noqa: BLE001 - only an optimisation
            return False

    def _finish(self) -> None:
        blocks, trailing = self.active, self.silent
        self.in_speech, self.active, self.voiced, self.silent = False, [], 0, 0
        self.pre.clear()
        if len(blocks) - trailing < self.min_blocks:
            return
        audio = np.concatenate([b for b, _ in blocks]).astype(np.float32)
        self.on_utterance(Utterance(audio, blocks[0][1], blocks[-1][1] + BLOCK / SAMPLE_RATE, self.peak))


def normalise_level(audio: np.ndarray, target_peak: float = 0.5, max_gain_db: float = 24.0) -> np.ndarray:
    """Automatic gain for one utterance before recognition: a quiet microphone (laptop array mic,
    user further away) is brought up to a normal level, so Vosk hears words at all and Whisper
    hallucinates less. Uses the 99.5th percentile instead of the single loudest sample (clicks);
    never attenuates, never clips."""
    if audio.size == 0:
        return audio
    peak = float(np.percentile(np.abs(audio), 99.5))
    if peak <= 1e-6:
        return audio
    gain = min(10.0 ** (max_gain_db / 20.0), target_peak / peak)
    if gain <= 1.0:
        return audio
    return np.clip(audio * gain, -0.99, 0.99).astype(np.float32)


Subscriber = Callable[[np.ndarray, float], None]


class AudioHub:
    """Opens the microphone once and fans blocks out to subscribers on a worker thread."""

    def __init__(self, device: Optional[int] = None) -> None:
        self.device = device
        self.subscribers: List[Subscriber] = []
        self._q: "queue.Queue[Optional[Tuple[np.ndarray, float]]]" = queue.Queue(maxsize=400)
        self._stream = None
        self._thread: Optional[threading.Thread] = None
        self.overflows = 0
        self.last_error: Optional[str] = None
        self.device_name = ""
        self.level_db = -120.0

    def subscribe(self, fn: Subscriber) -> None:
        self.subscribers.append(fn)

    def _callback(self, indata, frames, time_info, status) -> None:
        now = time.perf_counter()
        if status:
            self.last_error = str(status)
        try:
            t0 = now - frames / SAMPLE_RATE
            self._q.put_nowait((indata[:, 0].copy(), t0))
        except queue.Full:
            self.overflows += 1

    def _worker(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            block, t = item
            self.level_db = rms_db(block)
            for fn in self.subscribers:
                try:
                    fn(block, t)
                except Exception as exc:  # noqa: BLE001 - one bad subscriber must not stop audio
                    self.last_error = f"{getattr(fn, '__qualname__', fn)}: {exc!r}"

    def start(self) -> None:
        import sounddevice as sd
        self._thread = threading.Thread(target=self._worker, name="AudioHub", daemon=True)
        self._thread.start()
        self._stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                      blocksize=BLOCK, device=self.device, callback=self._callback)
        self._stream.start()
        try:
            info = sd.query_devices(self.device if self.device is not None else sd.default.device[0])
            self.device_name = str(info.get("name", ""))
        except Exception:  # noqa: BLE001
            self.device_name = "default microphone"

    def feed(self, block: np.ndarray, t: float) -> None:
        """For tests / file playback: push a block as if it came from the mic."""
        self._q.put((block.astype(np.float32), t))

    def start_worker_only(self) -> None:
        self._thread = threading.Thread(target=self._worker, name="AudioHub", daemon=True)
        self._thread.start()

    def close(self) -> None:
        try:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
        finally:
            self._q.put(None)
