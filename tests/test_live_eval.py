"""Live-length crops, live replay scoring, quick-setup split and best-recipe selection."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from synthetic import make_dataset  # noqa: E402

from canvas_app.common.vocabulary import ALL_CLASSES, CLASS_TO_INDEX, NON_COMMAND
from canvas_app.learning import live_eval as L
from canvas_app.learning.dataset import RawClip, load_clips, motion_energy, window_crops
from canvas_app.learning.recognizer import GestureRecognizer


def _take(label="swipe_down", seconds=1.8, fps=30, move=(0.6, 1.2), hand="Right"):
    """A hand resting, moving down between move[0]..move[1] s, then resting again."""
    ts = np.arange(int(seconds * fps)) / fps
    base = np.random.default_rng(0).uniform(0.4, 0.5, (21, 2))
    y = np.clip((ts - move[0]) / (move[1] - move[0]), 0, 1) * 0.3
    lm = base[None] + np.stack([np.zeros_like(y), y], 1)[:, None, :]
    return RawClip(lm, ts, hand, label, 640 / 480)


def test_window_crops_follow_the_motion():
    raw = _take()
    crops = window_crops(raw, "u", "x.npz")
    assert crops and all(c.crop and c.features.shape == (32, 21, 5) for c in crops)
    e = motion_energy(raw.landmarks)
    for c in crops:                       # every crop holds most of the movement
        t0 = float(c.path.split("@")[1])
        m = (raw.timestamps >= t0) & (raw.timestamps <= t0 + 1.0)
        assert e[m].sum() >= 0.6 * e.sum()
    held = window_crops(_take("fist", move=(9, 10)), "u", "x.npz")   # held pose: every window
    assert len(held) == len(np.arange(0, 1.8 - 1.0 + 1e-6, 0.15))
    assert window_crops(_take(seconds=0.3), "u", "x.npz") == []      # shorter than the live window


def test_load_clips_crops_and_raw(tmp_path):
    make_dataset(tmp_path, users=1, per_class=3)
    plain, _ = load_clips(tmp_path)
    both, _ = load_clips(tmp_path, crops=True, keep_raw=True)
    whole = [c for c in both if not c.crop]
    assert len(whole) == len(plain) and len(both) > len(plain)
    assert all(c.raw is not None for c in whole) and all(c.raw is None for c in both if c.crop)


def _fixed_runner(label):
    """A fake model that is always 99% sure of `label`."""
    logits = np.zeros(len(ALL_CLASSES))
    logits[CLASS_TO_INDEX[label]] = 8.0
    return lambda feats: (logits, np.ones(16) / 4.0)


def test_replay_uses_the_live_rules():
    rec = GestureRecognizer.from_runner(_fixed_runner("swipe_down"), ALL_CLASSES, 1.0, 0.7)
    assert L.replay(rec, _take()) == "swipe_down"
    lost = _take()
    lost.landmarks[:] = np.nan
    assert L.replay(rec, lost) is None                         # no hand, nothing fires
    m = L.live_metrics(rec, [_take(), _take("loop"), _take(NON_COMMAND)])
    assert m["live_recall"] == 0.5 and m["live_wrong"] == 0.5 and m["live_false_fire"] == 1.0
    assert m["live_score"] == 0.5 - 2 * 0.5 - 2 * 1.0
    quiet = GestureRecognizer.from_runner(_fixed_runner(NON_COMMAND), ALL_CLASSES, 1.0, 0.7)
    m = L.live_metrics(quiet, [_take(), _take(NON_COMMAND)])
    assert m["live_miss"] == 1.0 and m["live_false_fire"] == 0.0


def test_batched_replay_is_identical_to_frame_by_frame():
    rng = np.random.default_rng(1)
    w = rng.normal(0, 1, (32 * 21 * 5, len(ALL_CLASSES)))

    def batch(feats):                     # a deterministic "model" that depends on the input
        flat = feats.reshape(len(feats), -1)
        return flat @ w * 0.05, flat[:, :16] / (np.linalg.norm(flat[:, :16], axis=1, keepdims=True) + 1e-9)

    raws = [_take(lab, seconds=s, move=(m, m + 0.5)) for lab, s, m in
            [("swipe_down", 1.8, 0.4), ("loop", 2.0, 0.9), (NON_COMMAND, 1.4, 0.2), ("wave", 0.5, 0.1)]]
    for tau in (0.0, 0.3):
        rec = GestureRecognizer.from_runner(L.single_runner(batch), ALL_CLASSES, 1.0, tau, confirm_frames=2)
        assert L.replay_all(rec, raws) == L.replay_all(rec, raws, batch)


def test_personal_split_takes_k_per_gesture_and_hand(tmp_path):
    make_dataset(tmp_path, users=1, per_class=5)
    clips, _ = load_clips(tmp_path, keep_raw=True)
    setup, rest = L.personal_split(clips, k=2)
    assert len(setup) + len(rest) == len(clips)
    assert not any(ALL_CLASSES[c.label] == NON_COMMAND for c in setup)
    counts = {}
    for c in setup:
        counts[(c.label, c.handedness)] = counts.get((c.label, c.handedness), 0) + 1
    assert max(counts.values()) <= 2


def test_select_best_ranks_by_live_score(tmp_path):
    from canvas_app.learning import select_best as S

    def write(name, model, tag, score, wrong, init=None, extra=None, crops=True):
        r = {"model": model, "mean": {"live_score": score, "live_wrong": wrong, "live_recall": 0.9},
             "recipe": {"tag": tag, "init": init, "extra": extra, "extra_cap": 400, "crops": crops, "epochs": 60}}
        (tmp_path / name).write_text(json.dumps(r))
    write("cnn_scratch_lopo.json", "cnn", "_scratch", 0.70, 0.02)
    write("gru_jester_mix400_lopo.json", "gru", "_jester_mix400", 0.85, 0.01,
          init="models\\pretrained\\{model}_jester.pt", extra="data\\clips_jester\\train")
    write("cnn_jester_mix400_lopo.json", "cnn", "_jester_mix400", 0.85, 0.01,
          init="models\\pretrained\\{model}_jester.pt", extra="data\\clips_jester\\train", crops=False)
    (tmp_path / "old_lopo.json").write_text(json.dumps({"model": "stgcn", "mean": {"accuracy": 1.0}}))
    rows = S.ranking(tmp_path)
    assert [r["file"] for r in rows][:2] == ["cnn_jester_mix400_lopo.json", "gru_jester_mix400_lopo.json"]
    assert len(rows) == 3                                       # results without live scores ignored
    args = S.final_args(rows[0])
    assert args[:3] == ["--model", "cnn", "--final"] and "--no-crops" in args
    assert args[args.index("--extra-cap") + 1] == "400"
    assert S.main(["--results", str(tmp_path)]) == 0
    assert json.loads((tmp_path / "best.json").read_text())["best"]["model"] == "cnn"


def test_interim_split_keeps_takes_whole():
    """Windows cut from one take must never land in two splits (train/calibration/test leak)."""
    import numpy as np
    from canvas_app.learning.dataset import Clip
    from canvas_app.learning.train_interim import split_takes
    feats = np.zeros((32, 21, 5), np.float32)
    clips = []
    for lab in (0, 8):
        for k in range(10):
            path = f"{lab}/{k:03d}.npz"
            clips.append(Clip(feats, lab, "p01", "Right", path))
            clips += [Clip(feats, lab, "p01", "Right", path, crop=True) for _ in range(3)]
    parts = split_takes(clips)
    where = {}
    for i, part in enumerate(parts):
        for c in part:
            assert where.setdefault(c.path, i) == i
    whole = [sum(not c.crop for c in part) for part in parts]
    assert whole == [12, 4, 4] and sum(len(p) for p in parts) == len(clips)
    # 'none' (label 8) is split in time order: earliest sessions train, latest test
    none_test = sorted(c.path for c in parts[2] if c.label == 8 and not c.crop)
    assert none_test == ["8/008.npz", "8/009.npz"]
