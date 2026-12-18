"""Teammate's collector format -> our clip format, readable by the trainer."""
import json

import numpy as np

from canvas_app.learning.dataset import load_clips
from canvas_app.learning.import_pavan import run


def his_clip(path, label, participant="P02", missing=0, meta=True):
    t = np.linspace(0, 1.2, 32)
    lm = np.zeros((32, 21, 3), np.float32)
    lm[:, :, 0] = 0.5 + 0.02 * np.arange(21)[None, :] - 0.2 * t[:, None]      # moving left
    lm[:, :, 1] = 0.5 + 0.01 * np.arange(21)[None, :]
    present = np.ones(32, np.uint8)
    present[:missing] = 0
    lm[:missing] = 0
    md = {"participant_id": participant, "label": label, "hand": "right", "camera_resolution": [1280, 720],
          "clip_id": path.stem, "context": "gesture"}
    path.parent.mkdir(parents=True, exist_ok=True)
    kw = {"metadata_json": np.asarray(json.dumps(md))} if meta else {}
    np.savez_compressed(path, landmarks=lm, hand_present=present, timestamps=t, **kw)


def test_import_converts_and_trainer_can_read_it(tmp_path):
    src, dest = tmp_path / "gesture_dataset", tmp_path / "clips"
    his_clip(src / "P02" / "S01" / "20261201_101010_000001_swipe_left.npz", "swipe_left", missing=4)
    his_clip(src / "P01" / "S01" / "20261201_101011_000002_pinch_drag.npz", "pinch_drag", participant="P01")
    his_clip(src / "P03" / "S01" / "20261201_101012_000003_fist.npz", "fist", participant="P03", missing=20)
    his_clip(src / "P03" / "S01" / "20261201_101013_000004_peace.npz", "peace", participant="P03", meta=False)
    r = run(src, dest)
    # P01 and P02 are the same person: one user, so the held-out-person test can't leak
    assert r["written"] == 3 and r["participants"]["pv_person1"] == {"pinch_drag": 1, "swipe_left": 1}
    assert r["skipped"] == {"hand missing in 62% of frames": 1}
    files = sorted((dest / "pv_person1" / "swipe_left").glob("*.npz"))
    assert len(files) == 1 and files[0].name.startswith("P02_S01_")
    z = np.load(files[0])
    assert str(z["handedness"]) == "Right" and abs(float(z["aspect"]) - 16 / 9) < 1e-6
    assert np.isnan(z["landmarks"][:4]).all() and np.isfinite(z["landmarks"][4:]).all()
    assert z["landmarks"][-1, 0, 0] < z["landmarks"][4, 0, 0]        # never mirrored
    clips, skipped = load_clips(dest)
    assert len(clips) == 3 and not skipped and {c.user for c in clips} == {"pv_person1", "pv_person2"}
    assert run(src, dest)["already_there"] == 3                      # running twice is harmless
