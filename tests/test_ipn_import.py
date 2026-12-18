"""IPN Hand importer (16 Dec): annotations, windows, mirroring."""
import numpy as np

from canvas_app.learning import ipn_import as ipn


def _lm(n, dx=0.0):
    lm = np.zeros((n, 21, 3))
    lm[:, :, 0] = 0.5 + np.linspace(0, dx, n)[:, None]
    lm[:, :, 1] = 0.5
    return lm


def test_annotations_and_hand(tmp_path):
    (tmp_path / "Annot_List.txt").write_text(
        "video,label,id,t_start,t_end,frames\nv1,D0X,1,1,17,17\nv1,B0A,2,18,250,233\n", encoding="utf-8")
    (tmp_path / "metadata.csv").write_text("Video Name,Frames,Sex,Hand\nv1,300,W,Left\n", encoding="utf-8")
    segs, hands = ipn.read_annotations(tmp_path)
    assert segs["v1"] == [("D0X", 1, 17), ("B0A", 18, 250)] and hands["v1"] == "Left"


def test_windows_point_several_throw_one_with_most_travel():
    ts = np.arange(300) / 30.0
    pts = ipn.windows_for("point", _lm(300), ts, 18, 250, 30.0, "B0A")
    assert len(pts) == ipn.MAX_POINT_WINDOWS and all(b - a == 42 for a, b in pts)
    lm = _lm(120)
    lm[60:84, :, 0] += np.linspace(0, -0.3, 24)[:, None]            # the throw
    lm[84:, :, 0] -= 0.3
    (w,) = ipn.windows_for("swipe_left", lm, ts[:120], 60, 84, 30.0, "G05")
    assert w[1] - w[0] == 36 and w[0] <= 60 and w[1] >= 84
    gone = _lm(120)
    gone[:, 0, 0] = np.nan                                           # hand never found: nothing kept
    assert ipn.windows_for("swipe_left", gone, ts[:120], 60, 84, 30.0, "G05") == []


def test_mirroring_from_throw_left_direction():
    assert ipn.decide_flip([0.2, 0.25], [-0.2])[0] is True               # un-mirrored webcam: flip
    assert ipn.decide_flip([-0.2], [0.2, 0.3])[0] is False
    assert "UNCLEAR" in ipn.decide_flip([0.1], [0.2])[1]


def test_stranger_eval_reads_clips_and_model_name(tmp_path):
    import json
    from canvas_app.learning import stranger_eval as se
    from canvas_app.learning.dataset import save_clip
    save_clip(tmp_path / "clips" / "point" / "a.npz", _lm(40), np.arange(40) / 30.0, "Right", "point", "ipn", 4 / 3)
    raws = se.load_raws(tmp_path / "clips")
    assert len(raws) == 1 and raws[0].label == "point" and raws[0].landmarks.shape == (40, 21, 2)
    m = tmp_path / "m"
    m.mkdir()
    (m / "gru.onnx").write_bytes(b"")
    assert se.model_name(m) == "gru"
    (m / "active.json").write_text(json.dumps({"name": "cnn"}))
    assert se.model_name(m) == "cnn"


def test_stranger_people_split_and_caps(tmp_path):
    from pathlib import Path
    from canvas_app.learning import stranger_eval as se
    from canvas_app.learning.dataset import save_clip
    # IPN: the person is in the file name; other sources: one person per clip
    assert se.person_of(Path("x/test/point/1CM42_7_L_201_003_0.npz")) == "ipn:1CM42_7_L"
    assert se.person_of(Path("clips_hagrid/fist/fist_00012.npz")) != se.person_of(Path("clips_hagrid/fist/fist_00013.npz"))
    halves = {se.half_of(f"p{i}") for i in range(20)}
    assert halves == {"cal", "report"}
    for i in range(6):
        save_clip(tmp_path / "c" / "fist" / f"fist_{i:05d}.npz", _lm(40), np.arange(40) / 30.0, "Right", "fist", "h", 4 / 3)
    assert se.clip_spec(f"{tmp_path / 'c'}:4") == (tmp_path / "c", 4)
    assert len(se.load_raws(f"{tmp_path / 'c'}:4")) == 4 and len(se.load_raws(tmp_path / "c")) == 6
    cal, rep = se.load_raws(tmp_path / "c", "cal"), se.load_raws(tmp_path / "c", "report")
    assert len(cal) + len(rep) == 6


def test_per_gesture_threshold_is_only_ever_stricter():
    from canvas_app.learning.recognizer import GestureRecognizer
    from canvas_app.common.vocabulary import ALL_CLASSES
    rec = GestureRecognizer.from_runner(lambda f: (np.zeros(len(ALL_CLASSES)), None), ALL_CLASSES, 1.0, 0.9)
    assert rec.threshold("swipe_left") == 0.9
    rec.tau_class = {"swipe_left": 0.98, "point": 0.5}
    assert rec.threshold("swipe_left") == 0.98 and rec.threshold("point") == 0.9
