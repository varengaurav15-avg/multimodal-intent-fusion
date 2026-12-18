"""Controlled conflict trials (test mode): spacing x noise x condition, with ground truth.

Each trial the test canvas shows N round targets; one is green (the goal). The participant
follows a one-line instruction. The runtime decides as usual (mode="test": nothing is
executed) and every decision is logged next to the ground truth. Output:

  data/trials/<participant>_<stamp>/trials.jsonl     one line per trial (decision + evidence)
  data/trials/<participant>_<stamp>/summary.json     accuracy per condition / spacing / noise

Conditions
  voice_named    say "mark target K"                             (voice gives command + target)
  point_deictic  point at the goal and say "mark this"           (voice command, pointer target)
  gesture_only   point at the goal and show the peace sign       (gesture command + pointer)
  gaze_deictic   look at the goal (no hand) and say "mark this"  (needs gaze calibration)
  conflict       point at the goal but say a DIFFERENT target    (expected: clarify)

Noise is pink noise from the laptop speakers. Levels are relative (dBFS), so the honest
measure is the SNR the speech meter recorded, which is logged per trial.
"""
from __future__ import annotations

import json
import math
import random
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from canvas_app.fusion.types import Decision, Target

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOISE_DBFS = {"quiet": None, "noise_low": -32.0, "noise_high": -22.0}
INSTRUCTIONS = {
    "voice_named": "Say: “mark target {k}”",
    "point_deictic": "Point at the green target and say “mark this”",
    "gesture_only": "Point at the green target, then show a peace sign",
    "gaze_deictic": "Keep your hands down. Look at the green target and say “mark this”",
    "conflict": "Point at the green target but say “mark target {j}”",
}


@dataclass
class TrialConfig:
    participant: str = "P01"
    conditions: List[str] = field(default_factory=lambda: ["voice_named", "point_deictic", "gesture_only",
                                                           "conflict"])
    spacings: List[float] = field(default_factory=lambda: [0.26, 0.15, 0.09])   # centre distance, screen frac
    noise: List[str] = field(default_factory=lambda: ["quiet", "noise_high"])
    reps: int = 3
    n_targets: int = 6
    target_r: float = 0.035
    timeout_s: float = 8.0
    gap_s: float = 1.4
    seed: int = 0
    play_noise: bool = True


def grid_targets(n: int, spacing: float, r: float) -> List[Target]:
    cols = min(n, 3)
    rows = math.ceil(n / cols)
    out = []
    for i in range(n):
        cx, cy = i % cols, i // cols
        x = 0.5 + (cx - (cols - 1) / 2) * spacing
        y = 0.5 + (cy - (rows - 1) / 2) * spacing
        out.append(Target(f"t{i + 1}", f"target {i + 1}", round(x, 4), round(y, 4), r,
                          (f"circle {i + 1}", f"number {i + 1}"), "trial", True))
    return out


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """1/f noise by shaping white noise in the frequency domain; unit RMS."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    spec /= np.sqrt(f)
    x = np.fft.irfft(spec, n)
    return (x / (np.sqrt(np.mean(x ** 2)) + 1e-12)).astype(np.float32)


class NoisePlayer:
    def __init__(self, sr: int = 48000) -> None:
        self.sr = sr
        self.buf = pink_noise(sr * 20, np.random.default_rng(1))
        self.pos = 0
        self.gain = 0.0
        self.stream = None
        self.error = ""

    def set_level(self, dbfs: Optional[float]) -> None:
        self.gain = 0.0 if dbfs is None else float(10 ** (dbfs / 20.0))
        if self.gain > 0 and self.stream is None:
            try:
                import sounddevice as sd

                def cb(out, frames, _t, _s):
                    idx = (self.pos + np.arange(frames)) % len(self.buf)
                    self.pos = int((self.pos + frames) % len(self.buf))
                    out[:, 0] = self.buf[idx] * self.gain
                self.stream = sd.OutputStream(samplerate=self.sr, channels=1, dtype="float32", callback=cb)
                self.stream.start()
            except Exception as exc:  # noqa: BLE001
                self.error = repr(exc)

    def close(self) -> None:
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None


@dataclass
class Trial:
    index: int
    condition: str
    spacing: float
    noise: str
    goal: str
    said: Optional[str]           # target named in speech (voice_named / conflict)
    expected: str                 # "execute:<target>" or "clarify"
    instruction: str


def make_schedule(cfg: TrialConfig) -> List[Trial]:
    rng = random.Random(cfg.seed)
    out: List[Trial] = []
    blocks = list(cfg.noise)
    rng.shuffle(blocks)
    for noise in blocks:                       # noise in blocks (no on/off every trial)
        cells = [(c, s) for c in cfg.conditions for s in cfg.spacings for _ in range(cfg.reps)]
        rng.shuffle(cells)
        for cond, sp in cells:
            goal = rng.randrange(cfg.n_targets) + 1
            said = None
            if cond == "voice_named":
                said = goal
            elif cond == "conflict":
                said = rng.choice([k for k in range(1, cfg.n_targets + 1) if k != goal])
            expected = "clarify" if cond == "conflict" else f"execute:t{goal}"
            instr = INSTRUCTIONS[cond].format(k=goal, j=said)
            out.append(Trial(len(out), cond, sp, noise, f"t{goal}", None if said is None else f"t{said}",
                             expected, instr))
    return out


def score_outcome(trial: Trial, kind: str, best_target: Optional[str], best_command: Optional[str]) -> str:
    """correct | clarified | wrong | missed. 'clarified' is the right answer for conflicts."""
    if trial.expected == "clarify":
        if kind == "clarify":
            return "correct"
        if kind in ("execute", "confirm"):
            return "wrong"            # silently picked one side of a conflict
        return "missed"
    if kind in ("execute", "confirm") and best_command == "mark" and best_target == trial.goal:
        return "correct"
    if kind == "clarify":
        return "clarified"
    if kind in ("execute", "confirm"):
        return "wrong"
    return "missed"


class TrialRunner:
    def __init__(self, rt, cfg: TrialConfig) -> None:
        self.rt, self.cfg = rt, cfg
        self.schedule = make_schedule(cfg)
        self.results: List[Dict[str, Any]] = []
        self.current: Optional[Trial] = None
        self._cue_t = 0.0
        self._decision: Optional[Dict[str, Any]] = None
        self._got = threading.Event()
        self._stop = threading.Event()
        self.noise = NoisePlayer() if cfg.play_noise else None
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.out_dir = PROJECT_ROOT / "data" / "trials" / f"{cfg.participant}_{stamp}"
        self._thread: Optional[threading.Thread] = None
        if "gaze_deictic" in cfg.conditions and rt.gaze_model is None:
            self.schedule = [t for t in self.schedule if t.condition != "gaze_deictic"]

    # hooks
    def _on_decision(self, dec: Decision, info: Dict[str, Any]) -> None:
        if self.current is None or dec.t < self._cue_t:
            return
        self._decision = {"decision": dec.as_dict(top_k=6), "info": info}
        self._got.set()

    def ui_event(self, msg: Dict[str, Any]) -> None:
        pass                                    # reserved: UI-side measurements

    def start(self) -> None:
        self.rt.mode = "test"
        if not self.rt.toggle.on:                # paused before the session: every trial would be "missed"
            self.rt.toggle.set(True, source="trials")
            self.rt.emit("toggle", on=True, source="trials")
        self.rt.decision_hooks.append(self._on_decision)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "config.json").write_text(json.dumps(asdict(self.cfg), indent=2), encoding="utf-8")
        self._thread = threading.Thread(target=self._run, name="trials", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._got.set()

    def status(self) -> Dict[str, Any]:
        done = len(self.results)
        return {"running": self._thread is not None and self._thread.is_alive(), "done": done,
                "total": len(self.schedule), "out_dir": str(self.out_dir), "summary": summarise(self.results)}

    def _run(self) -> None:
        rt = self.rt
        noise_level = "unset"
        try:
            rt.emit("trials", state="started", total=len(self.schedule), participant=self.cfg.participant)
            time.sleep(2.0)
            for tr in self.schedule:
                if self._stop.is_set():
                    break
                if tr.noise != noise_level:
                    noise_level = tr.noise
                    if self.noise is not None:
                        self.noise.set_level(NOISE_DBFS.get(noise_level))
                    rt.emit("trials", state="block", noise=noise_level)
                    time.sleep(1.5)
                targets = grid_targets(self.cfg.n_targets, tr.spacing, self.cfg.target_r)
                rt.target_override = targets
                rt.episode, rt.pending = None, None
                self.current, self._decision = tr, None
                self._got.clear()
                self._cue_t = time.perf_counter()
                rt.emit("trial", state="cue", index=tr.index, total=len(self.schedule), condition=tr.condition,
                        spacing=tr.spacing, noise=tr.noise, goal=tr.goal, instruction=tr.instruction,
                        targets=[{"id": t.id, "name": t.name, "x": t.x, "y": t.y, "r": t.r} for t in targets])
                self._got.wait(self.cfg.timeout_s)
                if self._stop.is_set():
                    break
                d = self._decision
                kind = d["decision"]["kind"] if d else "timeout"
                best = d["decision"].get("best") if d else None
                outcome = score_outcome(tr, kind, best and best.get("target"), best and best.get("command"))
                rec = asdict(tr) | {"kind": kind, "outcome": outcome,
                                    "latency_s": round((d["decision"]["t"] - self._cue_t), 3) if d else None,
                                    "snr_db": rt.speech.snr_db if rt.speech else None,
                                    "noise_error": self.noise.error if self.noise else "",
                                    # positions: offline re-scoring (baselines) needs them for friction
                                    "targets": [{"id": t.id, "x": t.x, "y": t.y, "r": t.r} for t in targets],
                                    "result": d}
                self.results.append(rec)
                with (self.out_dir / "trials.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, default=str) + "\n")
                db = getattr(rt, "db", None)
                if db is not None:
                    try:
                        db.add_trial(self.out_dir.name, self.cfg.participant, rec)
                    except Exception:  # noqa: BLE001 - trials.jsonl above already has it
                        pass
                rt.emit("trial", state="result", index=tr.index, outcome=outcome, kind=kind,
                        best=best, goal=tr.goal)
                self.current = None
                time.sleep(self.cfg.gap_s)
        finally:
            if self.noise is not None:
                self.noise.close()
            if self._on_decision in rt.decision_hooks:
                rt.decision_hooks.remove(self._on_decision)
            rt.target_override = None
            rt.mode = "demo"
            summ = summarise(self.results)
            (self.out_dir / "summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
            rt.emit("trials", state="finished", summary=summ, out_dir=str(self.out_dir))


def summarise(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    def acc(rows):
        n = len(rows)
        if not n:
            return None
        c = sum(r["outcome"] == "correct" for r in rows)
        w = sum(r["outcome"] == "wrong" for r in rows)
        lat = [r["latency_s"] for r in rows if r.get("latency_s") is not None]
        return {"n": n, "correct": round(c / n, 3), "wrong": round(w / n, 3),
                "clarified": round(sum(r["outcome"] == "clarified" for r in rows) / n, 3),
                "missed": round(sum(r["outcome"] in ("missed",) or r["kind"] == "timeout" for r in rows) / n, 3),
                "latency_median_s": round(float(np.median(lat)), 3) if lat else None}
    out: Dict[str, Any] = {"overall": acc(results)}
    for key in ("condition", "spacing", "noise"):
        out[f"by_{key}"] = {str(v): acc([r for r in results if r[key] == v])
                            for v in sorted({r[key] for r in results}, key=str)}
    return out
