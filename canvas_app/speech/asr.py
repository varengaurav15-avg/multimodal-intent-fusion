"""Open-vocabulary speech recognition: Whisper (faster-whisper) on the GPU, word timestamps.

Users can say anything; the LLM later maps it onto the actions that are possible.
Each word keeps its time (perf_counter seconds) so "this"/"there" can be matched to
where the hand pointed at that moment.
"""
from __future__ import annotations

import os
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
        self.hotwords = ""

    def set_vocabulary(self, words: List[str]) -> None:
        """Domain words (part names, commands) make Whisper more likely to hear them right."""
        self.hotwords = " ".join(sorted(set(words)))[:800]

    def warmup(self) -> None:
        self.transcribe(np.zeros(16000, np.float32), 0.0)

    def transcribe(self, audio: np.ndarray, t_start: float) -> Transcript:
        t0 = time.perf_counter()
        segments, _info = self.model.transcribe(
            audio, language=self.language, beam_size=1, word_timestamps=True,
            condition_on_previous_text=False, vad_filter=False, temperature=0.0,
            hotwords=self.hotwords or None, without_timestamps=False)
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
