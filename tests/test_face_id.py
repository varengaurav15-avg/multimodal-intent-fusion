"""Face ID logic without the ArcFace model: alignment, matching rules, enrollment ring, liveness."""
import numpy as np
import pytest

from canvas_app.security.face_id import (ARCFACE_DST, EnrollmentSession, LivenessChallenge, align_face,
                                         face_quality, identify)


def unit(v):
    return v / np.linalg.norm(v)


def person(rng, n=20, spread=0.25):
    """n embeddings of one person: a centre plus noise (cosine ~0.7-0.9 to each other)."""
    c = unit(rng.standard_normal(512))
    return np.stack([unit(c + spread * unit(rng.standard_normal(512))) for _ in range(n)]), c


def test_align_maps_points_onto_arcface_template():
    # each pixel stores its own coordinates, so we can read back where a crop pixel came from
    yy, xx = np.mgrid[0:480, 0:640]
    frame = np.stack([xx * 255 / 639, yy * 255 / 479, np.zeros_like(xx)], -1).astype(np.uint8)
    s, tx, ty = 2.2, 250.0, 120.0
    pts = (ARCFACE_DST * s + [tx, ty]).astype(np.float32)
    crop = align_face(frame, pts)
    assert crop.shape == (112, 112, 3)
    for (u, v), (x, y) in zip(ARCFACE_DST, pts):
        px = crop[int(round(v)), int(round(u))].astype(float)
        assert abs(px[0] - x * 255 / 639) < 3 and abs(px[1] - y * 255 / 479) < 3


def test_quality_rejects_small_and_dark_faces():
    pts = (ARCFACE_DST * 0.5).astype(np.float32)          # eyes ~18 px apart
    assert face_quality(np.zeros((480, 640, 3), np.uint8), pts, np.zeros((112, 112, 3), np.uint8))[1] == "move closer"
    big = (ARCFACE_DST * 2).astype(np.float32)
    assert face_quality(np.zeros((480, 640, 3), np.uint8), big, np.zeros((112, 112, 3), np.uint8))[1] == "more light please"


def test_identify_accepts_owner_rejects_stranger_and_lookalike():
    rng = np.random.default_rng(1)
    a, ca = person(rng)
    b, cb = person(rng)
    gallery = {"varun": a[:15], "pavan": b[:15]}
    assert identify(a[16], gallery).user == "varun"
    assert identify(b[17], gallery).user == "pavan"
    stranger, _ = person(rng)
    assert identify(stranger[0], gallery).user is None      # guest
    # a look-alike sitting between two enrolled people must not be accepted as either
    mid = unit(ca + cb)
    res = identify(mid, gallery)
    assert res.user is None or res.score - res.second >= 0.05


def test_enrollment_ring_fills_by_pose():
    rng = np.random.default_rng(2)
    s = EnrollmentSession(per_pose=2)
    poses = [(0, 0), (-15, 0), (15, 0), (0, -12), (0, 12)]
    t = 0.0
    for _ in range(2):
        for yaw, pitch in poses:
            t += 0.3
            got = s.add(unit(rng.standard_normal(512)), yaw, pitch, 0.9, "ok", t)
            assert got is not None
    assert s.done and s.embeddings().shape == (10, 512)
    s2 = EnrollmentSession()
    assert s2.add(unit(rng.standard_normal(512)), 0, 0, 0.2, "more light please", 1.0) is None
    assert s2.hint == "more light please"


def test_liveness_blink_then_turn():
    lv = LivenessChallenge(["blink", "turn"], 0.0)
    open_eyes = {"eyeBlinkLeft": 0.05, "eyeBlinkRight": 0.05}
    closed = {"eyeBlinkLeft": 0.8, "eyeBlinkRight": 0.8}
    seq = [(0.1, open_eyes, 0), (0.3, closed, 0), (0.5, open_eyes, 0),       # blink
           (0.7, open_eyes, 0), (1.0, open_eyes, 20), (1.4, open_eyes, 2)]   # turn and back
    for t, bs, yaw in seq:
        lv.update(t, bs, yaw, True)
    assert lv.passed


def test_liveness_fails_on_photo_or_face_swap():
    lv = LivenessChallenge(["blink", "turn"], 0.0)
    for k in range(200):                                    # a photo never blinks
        lv.update(k * 0.1, {"eyeBlinkLeft": 0.05, "eyeBlinkRight": 0.05}, 0.0, True)
    assert lv.failed and not lv.passed
    lv2 = LivenessChallenge(["blink", "turn"], 0.0)
    lv2.update(0.1, {}, 0.0, same_face=False)
    assert lv2.failed
