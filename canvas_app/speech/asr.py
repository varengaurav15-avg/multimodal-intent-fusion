"""Open-vocabulary speech recognition: Whisper (faster-whisper) on the GPU, word timestamps.

Users can say anything; the LLM later maps it onto the actions that are possible.
Each word keeps its time (perf_counter seconds) so "this"/"there" can be matched to
where the hand pointed at that moment.
"""
from __future__ import annotations

import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DLL_HANDLES = []


def add_cuda_dll_dirs() -> None:
    """Windows: make the pip-installed cuBLAS / cuDNN DLLs visible to CTranslate2."""
    if sys.platform != "win32" or _DLL_HANDLES:
        return
    for mod_name in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_runtime", "nvidia.cuda_nvrtc"):
        try:
            mod = __import__(mod_name, fromlist=["__path__"])
            for base in list(mod.__path__):
                bin_dir = os.path.join(base, "bin")
                if os.path.isdir(bin_dir):
                    _DLL_HANDLES.append(os.add_dll_directory(bin_dir))
                    os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
        except Exception:  # noqa: BLE001 - optional package
            continue


@dataclass
class Word:
    word: str
    start: float          # perf_counter seconds
    end: float
    prob: float


@dataclass
class Transcript:
    text: str
    words: List[Word] = field(default_factory=list)
    confidence: float = 0.0       # mean word probability
    no_speech_prob: float = 0.0
    latency_ms: float = 0.0
    model: str = ""
    # kept although the hallucination filter flagged it: a loud, plain command (see SpeechService._rescue)
    rescued: bool = False


# Whisper's typical output on room noise / breathing (seen live: "you", "uh", "the there").
FILLER_HALLUCINATIONS = {
    "you", "uh", "um", "hmm", "mm", "ah", "oh", "the", "so", "okay", "bye", "thank you", "thanks",
    "thank you very much", "thanks for watching", "thank you for watching", "please subscribe",
}
MIN_WORD_CONF = 0.35          # live noise hallucinations scored 0.01-0.15
MIN_FILLER_CONF = 0.6
MAX_NO_SPEECH = 0.8
# 12 s of speech is at most ~50 words (~70 tokens). Noise loops ("good good good ...") ran to
# Whisper's 448-token limit and held the queue for over a second before being dropped anyway.
MAX_NEW_TOKENS = 128


def hallucination_reason(tr: "Transcript") -> Optional[str]:
    """Why a Whisper transcript looks like noise rather than speech, or None if it looks real."""
    if tr.no_speech_prob >= MAX_NO_SPEECH:
        return f"no_speech {tr.no_speech_prob:.2f}"
    if tr.words and tr.confidence < MIN_WORD_CONF:
        return f"low confidence {tr.confidence:.2f}"
    norm = " ".join("".join(ch for ch in tr.text.lower() if ch.isalnum() or ch.isspace()).split())
    if norm in FILLER_HALLUCINATIONS and tr.confidence < MIN_FILLER_CONF:
        return f"filler '{norm}' {tr.confidence:.2f}"
    toks = norm.split()
    if len(toks) >= 6 and len(set(toks)) / len(toks) <= 0.35:      # "the there the there the there ..."
        return "repetition loop"
    return None


def collapse_repeats(text: str, max_unit: int = 6) -> Optional[str]:
    """'Undo. Undo. Undo. Undo...' -> 'Undo': the phrase a repetition loop repeats, when the whole text is
    that phrase said again and again (the last copy may be cut off). In a noisy room Whisper loops on a
    short command the user said once or twice (19 Dec log: "Next step. Next step. Next step..." dropped
    as a repetition loop). None if the text is not one phrase repeated at least twice."""
    words = re.findall(r"[A-Za-z0-9']+", text)
    toks = [w.lower() for w in words]
    while toks and toks[-1] in ("thank", "thanks", "you", "bye"):     # "... Next step. Thank you." (19 Dec)
        toks.pop()
    for p in range(1, min(max_unit, len(toks) // 2) + 1):
        unit = toks[:p]
        if all(toks[i] == unit[i % p] for i in range(len(toks))):
            return " ".join(words[:p])
    return None


class WhisperASR:
    def __init__(self, model: str = "large-v3-turbo", device: str = "auto",
                 compute_type: Optional[str] = None, language: str = "en") -> None:
        add_cuda_dll_dirs()
        from faster_whisper import WhisperModel
        local = PROJECT_ROOT / "models" / "whisper" / model
        source = str(local) if local.is_dir() else model
        self.language = language
        self.device = device
        self.model_name = model
        last_exc: Optional[Exception] = None
        attempts = [("cuda", compute_type or "float16"), ("cpu", "int8")] if device in ("auto", "cuda") \
            else [("cpu", compute_type or "int8")]
        self.model = None
        for dev, ct in attempts:
            try:
                self.model = WhisperModel(source, device=dev, compute_type=ct)
                self.device, self.compute_type = dev, ct
                break
            except Exception as exc:  # noqa: BLE001 - try the next option
                last_exc = exc
        if self.model is None:
            raise RuntimeError(f"Whisper could not start: {last_exc}")
        self.prompt = ""

    def set_vocabulary(self, words: List[str], prompt: str = "") -> None:
        """Domain context so Whisper hears part names right.

        A natural sentence (``prompt``) is used as Whisper's initial prompt. A bare word list is
        only a fallback: fed as ``hotwords`` it measured 47-107% word errors on quiet speech
        (Whisper treats it as text to continue), so it is joined into a sentence instead.
        """
        self.prompt = prompt.strip() or ("Words you may hear: " + ", ".join(sorted(set(words)))[:400] + ".")

    def warmup(self) -> None:
        self.transcribe(np.zeros(16000, np.float32), 0.0)

    def transcribe(self, audio: np.ndarray, t_start: float) -> Transcript:
        t0 = time.perf_counter()
        segments, _info = self.model.transcribe(
            audio, language=self.language, beam_size=1, word_timestamps=True,
            condition_on_previous_text=False, vad_filter=False, temperature=0.0,
            initial_prompt=self.prompt or None, without_timestamps=False,
            max_new_tokens=MAX_NEW_TOKENS)
        words: List[Word] = []
        texts: List[str] = []
        no_speech = 0.0
        for seg in segments:
            texts.append(seg.text)
            no_speech = max(no_speech, float(getattr(seg, "no_speech_prob", 0.0)))
            for w in seg.words or []:
                words.append(Word(w.word.strip(), t_start + float(w.start), t_start + float(w.end),
                                  float(w.probability)))
        conf = float(np.mean([w.prob for w in words])) if words else 0.0
        return Transcript(" ".join(t.strip() for t in texts).strip(), words, conf, no_speech,
                          (time.perf_counter() - t0) * 1000.0, f"{self.model_name}/{self.device}")
