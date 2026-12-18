"""Validation split used when there are too few participants to hold out a whole person."""
import numpy as np
import pytest

pytest.importorskip("torch")

from canvas_app.common.vocabulary import ALL_CLASSES, NON_COMMAND  # noqa: E402
from canvas_app.learning.dataset import Clip  # noqa: E402
from canvas_app.learning.train import split_holdout, take_group  # noqa: E402

NONE = ALL_CLASSES.index(NON_COMMAND)
FIST = ALL_CLASSES.index("fist")


def clip(user, label, path, crop=False):
    return Clip(features=np.zeros((32, 21, 5), np.float32), label=label, user=user,
                handedness="Right", path=path, crop=crop)


def test_crops_follow_their_take():
    clips = []
    for u in ("a", "b"):
        for k in range(10):
            p = f"data/clips/{u}/fist/take_{k}.npz"
            clips += [clip(u, FIST, p), clip(u, FIST, f"{p}@0.20", crop=True), clip(u, FIST, f"{p}@0.40", crop=True)]
    train, val = split_holdout(clips, fraction=0.2, seed=0)
    assert len(train) + len(val) == len(clips)
    tr, va = {take_group(c) for c in train}, {take_group(c) for c in val}
    assert not tr & va
    for u in ("a", "b"):                      # every person contributes to both sides
        assert sum(c.user == u and not c.crop for c in val) == 2
        assert sum(c.user == u and not c.crop for c in train) == 8


def test_none_windows_grouped_by_session():
    teammate = [clip("p", NONE, f"x/none/P01_S03_20261129_1131{s:02d}_{k}.npz") for s in range(3) for k in range(4)]
    ours = [clip("g", NONE, f"y/none/20261209_1245{s}_left_{k:03d}.npz") for s in range(3) for k in range(5)]
    assert len({take_group(c) for c in teammate}) == 1          # same minute of one session
    assert len({take_group(c) for c in ours}) == 3              # one group per recording
    train, val = split_holdout(ours, fraction=0.34, seed=1)
    assert len(val) == 5 and len(train) == 10


def test_too_few_takes_stay_in_training():
    clips = [clip("a", FIST, f"t{k}.npz") for k in range(2)]
    train, val = split_holdout(clips)
    assert len(train) == 2 and not val


def test_best_tau_floor_uses_held_out_scores():
    from canvas_app.learning.train import TAU_FLOORS, best_tau_floor
    def fold(scores):
        return {"live_sweep": {f"{f:.2f}": {"live_recall": 0.5, "live_wrong": 0.0, "live_false_fire": 0.0,
                                            "live_score": scores.get(f, 0.0)} for f in TAU_FLOORS}}
    floor, mean = best_tau_floor([fold({0.7: 0.6, 0.8: 0.4}), fold({0.7: 0.4, 0.8: 0.5})])
    assert floor == 0.7 and abs(mean["live_score"] - 0.5) < 1e-9
    floor, _ = best_tau_floor([fold({0.6: 0.3, 0.9: 0.3})])        # tie: the safer, higher floor
    assert floor == 0.9
    assert best_tau_floor([{}]) == (0.0, {})


def test_select_best_passes_the_floor_to_final_training():
    from canvas_app.learning.select_best import final_args
    args = final_args({"model": "cnn", "tau_floor": 0.8, "recipe": {"epochs": 60, "init": None, "extra": None}})
    assert args[args.index("--tau-floor") + 1] == "0.80"
    assert "--tau-floor" not in final_args({"model": "cnn", "tau_floor": 0.0, "recipe": {}})


def test_several_extra_sources_each_with_its_own_cap():
    """16 Dec: Jester (motion) and HaGRID (held poses from ~22k people) are mixed in with separate caps."""
    from pathlib import Path
    from canvas_app.learning.select_best import final_args
    from canvas_app.learning.train import extra_specs
    assert extra_specs(["data/clips_jester/train:400", "data/clips_hagrid"], 1500) == [
        (Path("data/clips_jester/train"), 400), (Path("data/clips_hagrid"), 1500)]
    assert extra_specs([r"C:\data\clips_hagrid:900"], 1500) == [(Path(r"C:\data\clips_hagrid"), 900)]
    args = final_args({"model": "cnn", "recipe": {"extra": ["data/clips_jester/train:400", "data/clips_hagrid:1500"]}})
    i = args.index("--extra")
    assert args[i + 1:i + 3] == ["data/clips_jester/train:400", "data/clips_hagrid:1500"]
    old = final_args({"model": "cnn", "recipe": {"extra": "data\\clips_jester\\train", "extra_cap": 400}})
    assert old[old.index("--extra") + 1] == "data\\clips_jester\\train"     # older results still re-train
