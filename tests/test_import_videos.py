"""Volunteer gesture videos -> clips (learning/import_videos.py), with a fake tracker (no video decoding)."""
from pathlib import Path

import numpy as np

from canvas_app.learning import import_videos as iv

FPS = 30.0


def hand(x, y):
    pts = np.zeros((21, 3), np.float32)
    pts[:, 0], pts[:, 1] = x, y
    pts[0, :2] = (x, y + 0.15)              # wrist
    pts[9, :2] = (x, y + 0.05)              # middle knuckle: hand length 0.1
    pts[8, :2] = (x, y)                     # index tip
    pts[4, :2] = (x - 0.05, y + 0.05)       # thumb tip
    return pts


def rep(xs, y=0.4):
    """Raise the hand into view, move along xs, drop it to the lap."""
    up = [hand(xs[0], y + 0.6 * (1 - k / 8)) for k in range(1, 9)]
    down = [hand(xs[-1], y + 0.6 * k / 8) for k in range(1, 9)]
    return up + [hand(x, y) for x in xs] + down


def video(reps, labels):
    """reps: list of frame lists; labels: MediaPipe handedness per rep. Hand out of view between reps."""
    frames, labs = [], []
    gap = [np.full((21, 3), np.nan, np.float32)] * 15
    for r, lab in zip(reps, labels):
        frames += gap + r
        labs += [None] * len(gap) + [lab] * len(r)
    frames += gap
    labs += [None] * len(gap)
    lm = np.stack(frames)
    return iv.Track(lm, labs, np.arange(len(lm)) / FPS, 16 / 9, FPS)


def test_file_names_to_gestures():
    assert iv.label_of(Path("Swipe Down (2).MOV")) == "swipe_down"
    assert iv.label_of(Path("3_pinch.mp4")) == "pinch_drag"
    assert iv.label_of(Path("nothing.mp4")) == "none"
    assert iv.label_of(Path("swipe left.mp4")) == "swipe_left"
    assert iv.label_of(Path("IMG_2231.MOV")) is None


def test_reps_are_cut_where_the_hand_leaves_and_raising_is_trimmed():
    tr = video([rep(np.full(40, 0.5))] * 3, ["right"] * 3)
    reps = iv.find_reps(tr.ts, iv.present(tr.lm))
    assert len(reps) == 3
    a, b = reps[0]
    c0, c1 = iv.core(tr.lm, a, b)
    assert c0 - a >= 5 and b - c1 >= 5                 # most of the raise and the drop are cut off
    assert np.allclose(tr.lm[c0:c1, 8, 1], 0.4, atol=0.08)


def test_unmirrored_phone_video_is_flipped_and_hands_are_real():
    # an un-mirrored video: the person's swipe to THEIR left moves image-right, MediaPipe says "right"
    # for the right hand (it assumes un-mirrored images); right hand first, as the guide asks
    swipe = list(np.linspace(0.3, 0.7, 20))
    tr = video([rep(swipe)] * 4, ["right", "right", "left", "left"])
    fist = video([rep(np.full(40, 0.5))] * 4, ["right", "right", "left", "left"])
    tracks = {"swipe_left.mp4": tr, "fist.mp4": fist}

    import tempfile
    tmp = Path(tempfile.mkdtemp())
    (tmp / "anna").mkdir()
    for n in tracks:
        (tmp / "anna" / n).write_bytes(b"")
    res = iv.import_person(tmp / "anna", tmp / "clips", "vid_anna", tracker=lambda p: tracks[p.name],
                           log=lambda *a: None)
    assert res["mirror_flip"] is True
    got = {v["label"]: v for v in res["videos"]}
    assert got["swipe_left"]["kept"] == 4 and got["swipe_left"]["hands"] == {"Right": 2, "Left": 2}
    z = np.load(sorted((tmp / "clips" / "vid_anna" / "swipe_left").glob("*.npz"))[0])
    x = z["landmarks"][:, 0, 0]
    assert x[-1] < x[0]                                  # selfie view now: a swipe left moves image-left
    assert str(z["user"]) == "vid_anna" and str(z["label"]) == "swipe_left"


def test_mirror_decision_falls_back_to_hand_order():
    assert iv.decide_mirror(None, [1, 1, 0])[0] is True
    assert iv.decide_mirror(None, [-1, -1])[0] is False
    assert iv.decide_mirror(-1.2, [1])[0] is False       # the swipe direction wins
    assert iv.order_vote(["right"] * 5 + ["left"] * 5) == 1
    assert iv.order_vote(["left"] * 5 + ["right"] * 5) == -1
    assert iv.real_hand(["left", "left", None], flip=False) == "Right"   # mirrored video: label inverted


def test_nothing_video_is_sliced_into_windows():
    lm = np.stack([hand(0.5 + 0.1 * np.sin(k / 9), 0.5) for k in range(int(10 * FPS))])
    lm[100:140] = np.nan                                  # hand out of view for a moment
    wins = iv.none_windows(lm, np.arange(len(lm)) / FPS)
    assert 12 <= len(wins) <= 16
    assert all(np.isnan(lm[a:b, 0, 0]).mean() <= iv.MAX_MISSING for a, b in wins)
