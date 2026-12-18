"""Conflict-trial runner end to end, with a simulated participant reacting to each cue."""
import threading
import time

import numpy as np

import canvas_app.trials.runner as runner_mod
from canvas_app.server.runtime import PointerSample, Runtime, RuntimeOptions
from canvas_app.speech.understanding import SpeechInterpretation
from canvas_app.trials.runner import TrialConfig, TrialRunner, grid_targets, make_schedule, pink_noise


def test_schedule_and_grid():
    cfg = TrialConfig(reps=2, play_noise=False)
    sched = make_schedule(cfg)
    assert len(sched) == len(cfg.conditions) * len(cfg.spacings) * len(cfg.noise) * 2
    for t in sched:
        if t.condition == "conflict":
            assert t.expected == "clarify" and t.said != t.goal
    g = grid_targets(6, 0.15, 0.03)
    assert abs((g[1].x - g[0].x) - 0.15) < 1e-6


def test_pink_noise_is_unit_rms_and_low_heavy():
    x = pink_noise(48000, np.random.default_rng(0))
    assert abs(np.sqrt(np.mean(x ** 2)) - 1) < 1e-3
    spec = np.abs(np.fft.rfft(x)) ** 2
    assert spec[10:100].mean() > 10 * spec[-1000:].mean()


def test_runner_with_simulated_participant(tmp_path, monkeypatch):
    import canvas_app.core.profiles as profiles
    monkeypatch.setattr(profiles, "PROFILE_DIR", tmp_path / "profiles")
    monkeypatch.setattr(runner_mod, "PROJECT_ROOT", tmp_path)
    rt = Runtime(RuntimeOptions(camera=False, speech=False, log=False))
    rt.start()
    cfg = TrialConfig(conditions=["voice_named", "point_deictic", "conflict"], spacings=[0.26],
                      noise=["quiet"], reps=2, play_noise=False, gap_s=0.05, timeout_s=3.0)
    tr = TrialRunner(rt, cfg)
    real_sleep = time.sleep
    monkeypatch.setattr(runner_mod.time, "sleep", lambda s: real_sleep(min(s, 0.05)))
    stop = threading.Event()


    def participant():
        while not stop.is_set():
            try:
                ev = rt.events.get(timeout=0.1)
            except Exception:  # noqa: BLE001
                continue
            if ev["type"] != "trial" or ev["state"] != "cue":
                continue
            goal = next(t for t in ev["targets"] if t["id"] == ev["goal"])
            now = time.perf_counter()
            for k in range(12):
                rt.inject_sample(PointerSample(now + k * 0.03, (goal["x"], goal["y"]),
                                               ev["condition"] != "voice_named", None, 0.0, 0.0, True, True))
            real_sleep(0.4)
            cond = ev["condition"]
            if cond == "voice_named":
                s = SpeechInterpretation("mark target", "command", {"mark": 0.95}, {ev["goal"]: 0.95}, "named",
                                         asr_conf=0.95, understanding_conf=0.95)
            elif cond == "point_deictic":
                s = SpeechInterpretation("mark this", "command", {"mark": 0.95}, None, "pointed",
                                         deictic_time=now + 0.2, asr_conf=0.95, understanding_conf=0.95)
            else:
                other = next(t["id"] for t in ev["targets"] if t["id"] != ev["goal"])
                s = SpeechInterpretation("mark target", "command", {"mark": 0.95}, {other: 0.95}, "named",
                                         deictic_time=None, asr_conf=0.95, understanding_conf=0.95)
            rt.inject_speech(s)

    th = threading.Thread(target=participant, daemon=True)
    th.start()
    tr.start()
    tr._thread.join(timeout=60)
    stop.set()
    rt.stop()
    st = tr.status()
    assert st["done"] == len(tr.schedule) == 6
    s = st["summary"]
    assert s["by_condition"]["voice_named"]["correct"] == 1.0
    assert s["by_condition"]["point_deictic"]["correct"] == 1.0
    assert s["by_condition"]["conflict"]["wrong"] == 0.0, s["by_condition"]["conflict"]
    assert (tr.out_dir / "trials.jsonl").is_file() and (tr.out_dir / "summary.json").is_file()
    assert rt.mode == "demo" and rt.target_override is None


def test_trial_speech_needs_no_wake_word_and_never_reaches_the_agent(tmp_path, monkeypatch):
    """13 Dec: test mode still enforced "Hey Nova", so every voice trial ("mark target 4") would have been
    dropped as not called, and other speech went to the agent instead of the scored fusion."""
    import time as _t
    import canvas_app.core.profiles as profiles
    monkeypatch.setattr(profiles, "PROFILE_DIR", tmp_path / "profiles")
    rt = Runtime(RuntimeOptions(camera=False, speech=False, log=False))
    assert rt.opts.wake_word
    now = _t.perf_counter()
    assert not rt.speech_open(now)                 # demo scene: only after "Hey Nova"
    rt.mode = "test"
    assert rt.speech_open(now)                     # trials: plain commands count
    from canvas_app.speech.understanding import SpeechInterpretation
    asked = []
    rt.assistant.ask = lambda *a, **k: asked.append(a)
    rt._on_speech(SpeechInterpretation(text="mark target 4 then mark target 5", intent="command",
                                       command_probs={"mark": 1.0}, source="test"), now)
    assert asked == []                             # scored by the fusion, not handed to the agent
    rt.mode = "demo"


def test_a_session_switches_the_system_on(tmp_path, monkeypatch):
    import canvas_app.core.profiles as profiles
    monkeypatch.setattr(profiles, "PROFILE_DIR", tmp_path / "profiles")
    monkeypatch.setattr(runner_mod, "PROJECT_ROOT", tmp_path)
    rt = Runtime(RuntimeOptions(camera=False, speech=False, log=False))
    rt.toggle.set(False)
    tr = TrialRunner(rt, TrialConfig(conditions=["voice_named"], spacings=[0.26], noise=["quiet"], reps=1,
                                     play_noise=False))
    tr.start()
    tr.stop()
    assert rt.toggle.on
