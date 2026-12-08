"""Gaze calibration tests (no camera needed)."""
import math
import random

import pytest

from canvas_app.perception import gaze as G


def fake_hold(yaw, pitch, n=30, jitter=0.4, missing=0):
    rng = random.Random(0)
    out = [(yaw + rng.gauss(0, jitter), pitch + rng.gauss(0, jitter)) for _ in range(n - missing)]
    return out + [None] * missing


def make_cal(yaw_sign=1, pitch_sign=1, centre=(3.0, -5.0)):
    yc, pc = centre
    samples = {
        "centre": G.summarise_samples(fake_hold(yc, pc))[0],
        "right": G.summarise_samples(fake_hold(yc + yaw_sign * 20, pc))[0],
        "bottom": G.summarise_samples(fake_hold(yc, pc + pitch_sign * 12))[0],
    }
    return G.GazeCalibration.from_samples("tester", samples)


@pytest.mark.parametrize("ys,ps", [(1, 1), (-1, 1), (1, -1), (-1, -1)])
def test_mapping_hits_targets_for_any_sign_convention(ys, ps):
    cal = make_cal(ys, ps)
    assert cal.to_screen(cal.yaw_centre, cal.pitch_centre) == pytest.approx((0.5, 0.5), abs=1e-6)
    assert cal.to_screen(cal.yaw_right, cal.pitch_centre) == pytest.approx((1.0, 0.5), abs=1e-6)
    assert cal.to_screen(cal.yaw_centre, cal.pitch_bottom) == pytest.approx((0.5, 1.0), abs=1e-6)
    # Mirror points: looking left/up lands on the opposite edge (symmetric assumption)
    left_yaw = cal.yaw_centre - (cal.yaw_right - cal.yaw_centre)
    assert cal.to_screen(left_yaw, cal.pitch_centre)[0] == pytest.approx(0.0, abs=1e-6)
    # Clamped beyond the edge
    assert cal.to_screen(cal.yaw_right + 50 * ys, cal.pitch_centre)[0] == 1.0


def test_yaw_wraparound_near_180():
    cal = make_cal(centre=(175.0, 0.0))  # right target at 195 -> reported as -165
    assert cal.to_screen(-165.0, 0.0)[0] == pytest.approx(1.0, abs=0.01)


def test_rejects_moving_head_and_missing_face():
    assert G.summarise_samples(fake_hold(0, 0, jitter=6.0))[0] is None
    assert G.summarise_samples(fake_hold(0, 0, missing=15))[0] is None
    assert G.summarise_samples([])[0] is None


def test_rejects_too_small_head_turn():
    s = {"centre": G.summarise_samples(fake_hold(0, 0))[0],
         "right": G.summarise_samples(fake_hold(2, 0))[0],
         "bottom": G.summarise_samples(fake_hold(0, 12))[0]}
    with pytest.raises(ValueError):
        G.GazeCalibration.from_samples("x", s)


def test_sigma_has_floor_and_grows_with_jitter():
    cal = make_cal()
    assert cal.sigma_x >= G.SIGMA_FLOOR and cal.sigma_y >= G.SIGMA_FLOOR


def test_save_load_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "CALIBRATION_DIR", tmp_path)
    cal = make_cal()
    path = cal.save()
    assert path.exists()
    again = G.GazeCalibration.load("tester")
    assert again == cal
    assert G.GazeCalibration.load_latest() == cal


def test_gaze_probabilities():
    targets = {"blade": (0.70, 0.50), "bolt": (0.30, 0.50)}
    p = G.gaze_probabilities((0.68, 0.5), (0.08, 0.08), targets)
    assert math.isclose(sum(p.values()), 1.0) and p["blade"] > 0.99
    flat = G.gaze_probabilities(None, (0.08, 0.08), targets)
    assert flat == {"blade": 0.5, "bolt": 0.5}
    # Wide sigma -> close targets are nearly a coin flip (gaze is weak evidence)
    close = {"a": (0.50, 0.5), "b": (0.53, 0.5)}
    q = G.gaze_probabilities((0.51, 0.5), (0.10, 0.10), close)
    assert 0.45 < q["a"] < 0.6


def test_mapper_smooths_and_resets():
    cal = make_cal()
    m = G.GazeMapper(cal)
    assert m.update(None, None, 0.0) is None
    pts = [m.update(cal.yaw_right, cal.pitch_centre, i / 30) for i in range(60)]
    assert pts[-1][0] == pytest.approx(1.0, abs=0.02)


def test_pursuit_fit_recovers_mapping_with_lag_and_outliers():
    import math as m
    import random as r
    rng = r.Random(1)
    col = G.PursuitCollector("p")
    true_lag = 0.2
    for i in range(14 * 30):
        t = i / 30
        dx, dy = G.pursuit_dot(max(t - true_lag, 0))      # head trails the dot by 0.2 s
        yaw = 10 + (dx - 0.5) * 50 + rng.gauss(0, 0.3)      # 25 deg to each edge
        pitch = -4 + (dy - 0.5) * 30 + rng.gauss(0, 0.3)
        if i % 37 == 0:
            yaw += 25                                       # glance away
        if i % 53 == 0:
            yaw = pitch = None                              # face lost
        col.add(t, G.pursuit_dot(t), yaw, pitch)
    model = col.fit()
    assert abs(model.lag_s - true_lag) <= 0.06
    for tx, ty in [(0.2, 0.2), (0.8, 0.3), (0.5, 0.5), (0.3, 0.8)]:
        yaw = 10 + (tx - 0.5) * 50
        pitch = -4 + (ty - 0.5) * 30
        px, py = model.to_screen(yaw, pitch)
        assert m.dist((px, py), (tx, ty)) < 0.03
    assert model.sigma_x < 0.05


def test_pursuit_rejects_no_movement(tmp_path, monkeypatch):
    col = G.PursuitCollector("p")
    for i in range(300):
        col.add(i / 30, G.pursuit_dot(i / 30), 0.0, 0.0)
    with pytest.raises(ValueError):
        col.fit()


def test_load_either_kind(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "CALIBRATION_DIR", tmp_path)
    m = G.GazeModel("u", 0, 0, [0.5, 0.02, 0, 0, 0, 0], [0.5, 0, 0.03, 0, 0, 0], .05, .05, .2, 300)
    path = m.save(tmp_path / "u.json")
    again = G.load_calibration(path)
    assert isinstance(again, G.GazeModel) and again.to_screen(5, 0)[0] == pytest.approx(0.6)
    mapper = G.GazeMapper(again)
    assert mapper.update(5, 0, 0.0) is not None
