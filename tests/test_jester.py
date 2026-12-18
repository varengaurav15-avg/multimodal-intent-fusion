"""Jester extractor: label reading, selection, split-archive streaming, mirroring decision."""
import io
import tarfile
import zipfile

import numpy as np

from canvas_app.learning import jester_extract as je


def make_labels(path, rows_train, rows_val):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("jester_labels/train.csv", "\n".join(f"{v};{c}" for v, c in rows_train))
        z.writestr("jester_labels/validation.csv", "\n".join(f"{v};{c}" for v, c in rows_val))
        z.writestr("jester_labels/labels.csv", "Swiping Left\n")


def test_labels_and_selection(tmp_path):
    p = tmp_path / "jester-labels"
    make_labels(p, [("1", "Swiping Left"), ("2", "Turning Hand Clockwise"), ("3", "No gesture")],
                [("4", "Swiping Down"), ("5", "Sliding Two Fingers Up")])
    labels = je.read_labels(p)
    assert labels["4"] == ("val", "Swiping Down")
    sel = je.select(labels)
    assert sel["1"][2] == "swipe_left" and sel["4"][2] == "swipe_down" and sel["3"][2] == "none"
    assert "2" not in sel and "5" not in sel           # look-alikes are never used as negatives


def test_stream_split_archive(tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for vid in ("10", "11", "12"):
            for k in (2, 1, 3):                         # out of order on purpose
                data = f"{vid}-{k}".encode() * 50
                ti = tarfile.TarInfo(f"20bn-jester-v1/{vid}/{k:05d}.jpg")
                ti.size = len(data)
                tar.addfile(ti, io.BytesIO(data))
    blob = buf.getvalue()
    cut = [0, len(blob) // 3, 2 * len(blob) // 3, len(blob)]
    parts = []
    for i in range(3):
        f = tmp_path / f"20bnjester-v1-0{i}"
        f.write_bytes(blob[cut[i]:cut[i + 1]])
        parts.append(f)
    holder = {}
    got = dict(je.iter_videos(parts, {"10": 1, "12": 1}, holder))
    assert set(got) == {"10", "12"}
    assert [b[:4] for b in got["12"]] == [b"12-1", b"12-2", b"12-3"]
    assert holder["reader"].done == len(blob)


def _raw(path, cls, dx, mp_label="right"):
    T = 30
    lm = np.zeros((T, 21, 3), np.float32) + 0.5
    x = np.concatenate([np.full(8, 0.5), np.linspace(0.5, 0.5 + dx, 14), np.full(8, 0.5 + dx)])
    lm[:, :, 0] += (x - 0.5)[:, None]
    lm[:, 9, 1] -= 0.1                                  # hand scale
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, landmarks=lm, mp_label=mp_label, aspect=1.33, source_class=cls, detected=1.0)


def test_finalize_flips_unmirrored_jester(tmp_path):
    raw = tmp_path / "_raw"
    for i in range(5):
        _raw(raw / "train" / "swipe_left" / f"L{i}.npz", "Swiping Left", +0.3)   # moves image-right
        _raw(raw / "train" / "none" / f"R{i}.npz", "Swiping Right", -0.3)
    meta = je.finalize(raw, tmp_path)
    assert meta["flip_x"] and not meta["mirror_unclear"]
    z = np.load(tmp_path / "train" / "swipe_left" / "L0.npz")
    assert je.wrist_dx(z["landmarks"]) < 0               # now a left swipe moves image-left, like ours
    assert str(z["handedness"]) == "Right" and str(z["label"]) == "swipe_left"
    assert len(z["landmarks"]) == je.WINDOW_FRAMES


def test_finalize_keeps_mirrored_jester(tmp_path):
    raw = tmp_path / "_raw"
    for i in range(5):
        _raw(raw / "train" / "swipe_left" / f"L{i}.npz", "Swiping Left", -0.3)
        _raw(raw / "train" / "none" / f"R{i}.npz", "Swiping Right", +0.3)
    meta = je.finalize(raw, tmp_path)
    assert not meta["flip_x"]
    z = np.load(tmp_path / "train" / "swipe_left" / "L0.npz")
    assert str(z["handedness"]) == "Left"                # mirrored input: MediaPipe label is swapped


def test_more_set_maps_shaking_to_wave_and_turning_to_loop(tmp_path):
    p = tmp_path / "jester-labels"
    make_labels(p, [("1", "Shaking Hand"), ("2", "Turning Hand Clockwise"), ("3", "Swiping Left")],
                [("4", "Turning Hand Counterclockwise"), ("5", "No gesture")])
    sel = je.select(je.read_labels(p), which="more")
    assert sel == {"1": ("train", "Shaking Hand", "wave"), "2": ("train", "Turning Hand Clockwise", "loop"),
                   "4": ("val", "Turning Hand Counterclockwise", "loop")}
    assert je.LABEL_WINDOW["wave"] > je.WINDOW_FRAMES           # wave / loop recordings are longer
