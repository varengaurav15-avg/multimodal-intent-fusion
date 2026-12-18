"""Fixed-vocabulary safety net: Vosk with a restricted grammar.

Runs on every utterance in parallel with Whisper + LLM. It can only output words from the
scene vocabulary, never invent one. Used when the LLM is slow, unavailable or unsure, and
as the 'fixed vocabulary' baseline in the evaluation.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

from canvas_app.speech.asr import Transcript, Word

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ONE lock for every Vosk/Kaldi call in the process (this recogniser and the live captions in
# live.py). Two recognisers decoding at the same time crashed the whole server with a Windows access
# violation inside AcceptWaveform (11 Dec, twice; faulthandler trace in server_log.txt).
VOSK_LOCK = threading.RLock()


class GrammarRecognizer:
    def __init__(self, vocabulary: List[str], model_dir: Optional[Path] = None) -> None:
        from vosk import KaldiRecognizer, Model, SetLogLevel
        SetLogLevel(-1)
        candidates = [model_dir] if model_dir else [PROJECT_ROOT / "models" / "vosk-model-small-en-in-0.4",
                                                    PROJECT_ROOT / "models" / "vosk-model-small-en-us-0.15"]
        path = next((p for p in candidates if p and Path(p).is_dir()), None)
        if path is None:
            raise FileNotFoundError("No Vosk model found in models/")
        self.model_path = Path(path)
        self._model = Model(str(path))
        self._Kaldi = KaldiRecognizer
        self.vocabulary = sorted({w.lower() for w in vocabulary if w and " " not in w})

    def recognise(self, audio: np.ndarray, t_start: float) -> Transcript:
        """Recognise one whole utterance (float32, 16 kHz)."""
        pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
        with VOSK_LOCK:
            rec = self._Kaldi(self._model, 16000, json.dumps(self.vocabulary + ["[unk]"]))
            rec.SetWords(True)
            rec.AcceptWaveform(pcm)
            res = json.loads(rec.FinalResult())
        words = [Word(w["word"], t_start + float(w["start"]), t_start + float(w["end"]), float(w.get("conf", 1.0)))
                 for w in res.get("result", []) if w.get("word") and w["word"] != "[unk]"]
        conf = float(np.mean([w.prob for w in words])) if words else 0.0
        return Transcript(" ".join(w.word for w in words), words, conf, 0.0, 0.0, f"vosk:{self.model_path.name}")
