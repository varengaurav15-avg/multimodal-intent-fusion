"""JSON-lines event log: every decision with everything that went into it.

One file per session under logs/. Each line is one event:
    {"t": ..., "wall": "...", "type": "decision" | "speech" | "gesture" | "gate" | "action" | ...,
     ...payload}
Used for evaluation (false activations, wrong targets, latency), for training the learned
intent gate and weight network, and for debugging after a demo.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _jsonable(o: Any) -> Any:
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if hasattr(o, "as_dict"):
        return o.as_dict()
    if hasattr(o, "__dict__"):
        return {k: v for k, v in o.__dict__.items() if not k.startswith("_")}
    return str(o)


class EventLog:
    def __init__(self, directory: Optional[Path] = None, session: Optional[str] = None) -> None:
        self.dir = Path(directory or PROJECT_ROOT / "logs")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.session = session or time.strftime("%Y%m%d_%H%M%S")
        self.path = self.dir / f"session_{self.session}.jsonl"
        self._lock = threading.Lock()
        self._fh = open(self.path, "a", encoding="utf-8")
        self.count = 0

    def log(self, type_: str, **payload: Any) -> None:
        rec = {"t": time.perf_counter(), "wall": time.strftime("%Y-%m-%d %H:%M:%S"), "type": type_}
        rec.update(payload)
        line = json.dumps(rec, default=_jsonable, ensure_ascii=False)
        with self._lock:
            self._fh.write(line + "\n")
            self._fh.flush()
            self.count += 1

    def close(self) -> None:
        with self._lock:
            self._fh.close()
