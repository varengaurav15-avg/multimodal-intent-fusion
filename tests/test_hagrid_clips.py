"""HaGRID still hands -> held-pose clips (16 Dec): photo shape, hand side and motion transfer."""
import numpy as np

from canvas_app.learning import hagrid_clips as H


def _hand(right=True):
    """A flat open hand in true image units (y down), wrist at the bottom."""
    pts = np.zeros((21, 2))
    base = {0: (0.0, 0.0), 5: (-0.035, -0.09), 9: (-0.01, -0.1), 13: (0.015, -0.095), 17: (0.04, -0.08)}
    for j, xy in base.items():
        pts[j] = xy
    for f, (k0, dx) in enumerate([(1, -0.06), (5, -0.035), (9, -0.01), (13, 0.015), (17, 0.04)]):
        for s in range(1, 4 if f else 4):
            j = k0 + s if f else 1 + s - 1
            pts[min(j, 20)] = (dx, -0.1 - 0.03 * s) if f else (-0.04 - 0.015 * s, -0.03 - 0.01 * s)
    if not right:
        pts[:, 0] *= -1
    return pts + np.array([0.5, 0.6])


def _own():
    takes = []
    for i in range(6):
        for hand, right in (("Right", True), ("Left", False)):
            h = _hand(right)
            n = 30
            lm = np.zeros((n, 21, 3))
            for t in range(n):
                lm[t, :, :2] = (h + np.array([0.002 * t, 0.0])) / np.array([4 / 3, 1.0])
            takes.append((lm, 4 / 3, hand))
    return {"peace": takes, "point": takes, "fist": takes, "none": takes}


def test_photo_shape_is_found_from_the_palm():
    own = _own()
    t = H.palm_template(own)
    for a_true in H.ASPECTS:
        fake = _hand() * np.array([1 / a_true, 1.0])
        a, res, ratio = H.estimate_aspect(fake, t)
        assert a == a_true and res < 0.01 and ratio < H.CLEAR


def test_hand_side_rule_and_motion_transfer():
    own = _own()
    rule = H.chirality_rule(own)
    right, left = _hand(True), _hand(False)
    assert rule["peace"][H.chirality(right)] == "Right" and rule["peace"][H.chirality(left)] == "Left"
    m = H.motions(own)[("peace", "Right")][0]
    lm = H.synthesize(right, m, np.random.default_rng(0))
    assert lm.shape == (30, 21, 3) and not np.isnan(lm).any()
    drift = (lm[-1, 0, 0] - lm[0, 0, 0]) * m.aspect                # moves like the recording (0.058)
    assert abs(drift - 0.002 * 29) < 0.02
