"""Two open hands hold the 3-D view (17 Dec): zoom by pulling apart, turn / tilt by moving together."""
from types import SimpleNamespace

import numpy as np

import pytest

from canvas_app.perception import grab as G


@pytest.fixture(autouse=True)
def finger_rule(monkeypatch):
    """The grab's mechanics are tested with the finger rule (the trained detector is a file in models/)."""
    monkeypatch.setitem(G._MODEL, "w", None)


def hand(cx, cy, open_=True, size=0.08):
    """21 landmarks of a hand with its palm near (cx, cy), fingers up (open) or curled (fist)."""
    lm = np.zeros((21, 3), np.float32)
    lm[0] = (cx, cy + size, 0)                                   # wrist below the palm
    for i, (mcp, dx) in enumerate(((5, -0.03), (9, -0.01), (13, 0.01), (17, 0.03))):
        lm[mcp] = (cx + dx, cy, 0)
        reach = 0.9 * size if open_ else -0.5 * size             # curled: the tip comes back down
        for k in range(1, 4):
            lm[mcp + k] = (cx + dx, cy - reach * k / 3, 0)
    lm[1:5] = (cx - 0.05, cy + 0.03, 0)
    return SimpleNamespace(landmarks=lm)


def run(g, frames, t0=0.0, dt=1 / 30):
    out = []
    for i, hands in enumerate(frames):
        out += g.update(hands, t0 + i * dt, aspect=1.0)
    return out


def test_open_and_closed_hands_are_told_apart():
    assert G.is_open_hand(hand(0.3, 0.5).landmarks)
    assert not G.is_open_hand(hand(0.3, 0.5, open_=False).landmarks)


def test_hold_still_then_pull_apart_zooms_in_and_moving_right_turns_the_engine():
    g = G.TwoHandGrab()
    still = [[hand(0.35, 0.5), hand(0.65, 0.5)]] * 20               # 0.66 s still: grabbed
    ev = run(g, still)
    assert [e["kind"] for e in ev] == ["start"] and g.state.active
    apart = [[hand(0.35 - 0.005 * i, 0.5), hand(0.65 + 0.005 * i, 0.5)] for i in range(1, 25)]
    moves = [e for e in run(g, apart, t0=1.0) if e["kind"] == "move"]
    assert moves and sum(e["zoom"] for e in moves) > 1.0 and abs(sum(e["rotate"] for e in moves)) < 3
    right = [[hand(0.23 + 0.006 * i, 0.5), hand(0.77 + 0.006 * i, 0.5)] for i in range(1, 25)]
    moves = [e for e in run(g, right, t0=2.0) if e["kind"] == "move"]
    assert sum(e["rotate"] for e in moves) < -20                    # follows the hands like a mouse drag
    end = run(g, [[hand(0.4, 0.5)]] * 25, t0=3.0)                   # one hand dropped: let go
    assert end[-1]["kind"] == "end" and not g.state.active and g.blocking(3.6) and not g.blocking(5.0)


def test_moving_open_hands_never_grab_and_fists_never_grab():
    g = G.TwoHandGrab()
    talking = [[hand(0.35 + 0.03 * np.sin(i / 2), 0.5), hand(0.65, 0.5 + 0.03 * np.cos(i / 2))] for i in range(60)]
    assert run(g, talking) == [] and not g.state.active
    fists = [[hand(0.35, 0.5, open_=False), hand(0.65, 0.5, open_=False)]] * 40
    assert run(g, fists) == []
    low = [[hand(0.35, 0.85), hand(0.65, 0.85)]] * 40                # resting at the bottom of the picture
    assert run(g, low) == []
    one = [[hand(0.5, 0.5)]] * 40
    assert run(g, one) == []


def test_runtime_ignores_gestures_while_the_view_is_held(tmp_path, monkeypatch):
    from canvas_app.server.runtime import GestureInput
    from tests.test_runtime import drain, kinds, make_rt
    rt = make_rt(tmp_path, monkeypatch)
    rt.toggle.on = True
    frames = [[hand(0.35, 0.5), hand(0.65, 0.5)]] * 20
    for i, hands in enumerate(frames):
        rt._grab_step(hands, 100.0 + i / 30)
    assert rt.grab.state.active
    rt._on_gesture(GestureInput("swipe_left", 0.99, "right", 100.7, "model"), 100.7)
    ev = drain(rt)
    assert kinds(ev, "grab")[0]["on"] is True
    g = kinds(ev, "gesture")[-1]
    assert g["ignored"] == "moving view" and rt.episode is None
    assert rt.snapshot()["grab"]["active"] is True


def test_open_hand_features_are_mirror_and_size_invariant():
    a = hand(0.3, 0.5).landmarks
    b = a.copy()
    b[:, 0] = 1.0 - b[:, 0]                                         # the same hand seen mirrored
    c = a.copy()
    c[:, :2] = 0.5 + (c[:, :2] - 0.5) * 2.0                         # twice as close to the camera
    fa = G.open_features(a, 1.0)
    assert np.allclose(fa, G.open_features(b, 1.0), atol=1e-5) and np.allclose(fa, G.open_features(c, 1.0), atol=1e-5)


def test_trained_detector_is_used_when_present(monkeypatch):
    w = {"w0": np.zeros((44, 1)), "b0": np.array([5.0]), "mu": np.zeros(44), "sd": np.ones(44), "threshold": 0.5}
    monkeypatch.setitem(G._MODEL, "w", w)                           # a "model" that calls every hand open
    assert G.is_open_hand(hand(0.3, 0.5, open_=False).landmarks)
    assert not G.is_open_hand(hand(0.3, 0.5, open_=False).landmarks, use_model=False)


def test_false_start_counter_counts_each_still_open_stretch_once():
    from canvas_app.evaluation.grab_false_starts import arm_events
    still = np.stack([hand(0.4, 0.5).landmarks] * 40)
    ts = np.arange(40) / 30
    assert arm_events(still, ts, 1.0, use_model=False) == 1          # 1.3 s still: one arm, not many
    moving = np.stack([hand(0.3 + 0.01 * i, 0.5).landmarks for i in range(40)])
    assert arm_events(moving, ts, 1.0, use_model=False) == 0


def test_grab_survives_missed_frames_and_pushing_hands_together():
    g = G.TwoHandGrab()
    run(g, [[hand(0.3, 0.5), hand(0.7, 0.5)]] * 20)
    assert g.state.active
    # 8 fps on battery: a frame with one hand lost, then the hands pushed close together (zoom out)
    frames = [[hand(0.3, 0.5)]] + [[hand(0.3 + 0.012 * i, 0.5), hand(0.7 - 0.012 * i, 0.5)] for i in range(1, 15)]
    ev = run(g, frames, t0=1.0, dt=1 / 8)
    assert g.state.active and not [e for e in ev if e["kind"] == "end"]
    assert sum(e["zoom"] for e in ev if e["kind"] == "move") < -2


def test_arming_tolerates_a_missed_frame():
    g = G.TwoHandGrab()
    frames = [[hand(0.35, 0.5), hand(0.65, 0.5)]] * 3 + [[hand(0.35, 0.5)]] + [[hand(0.35, 0.5), hand(0.65, 0.5)]] * 2
    assert [e["kind"] for e in run(g, frames, dt=1 / 8)] == ["start"]


def test_raising_hands_to_grab_drops_the_gesture_they_fired(tmp_path, monkeypatch):
    from canvas_app.server.runtime import GestureInput
    from tests.test_runtime import drain, kinds, make_rt
    rt = make_rt(tmp_path, monkeypatch)
    rt.toggle.on = True
    rt._on_gesture(GestureInput("swipe_left", 0.95, "left", 100.0, "model"), 100.0)
    assert rt.episode is not None
    rt._on_grab_start(100.6)
    assert rt.episode is None
    assert kinds(drain(rt), "gesture")[-1]["ignored"] == "moving view"
