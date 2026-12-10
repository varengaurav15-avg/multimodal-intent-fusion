"""Face ID slow adaptation: follows a gradual change in looks, never learns a different person."""
import numpy as np

from canvas_app.core.profiles import ProfileStore
from canvas_app.security.face_id import (ADAPT_EVERY_S, ADAPT_MIN_ANCHOR, FaceAdapter, identify)

D = 512
RNG = np.random.default_rng(0)


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


A = _unit(RNG.normal(0, 1, D))                       # the person at enrolment
DRIFT = _unit(RNG.normal(0, 1, D) - (RNG.normal(0, 1, D) @ A) * A)   # the way their look changes
DRIFT = _unit(DRIFT - (DRIFT @ A) * A)


def sample(theta_deg, n=1, noise=0.5 / np.sqrt(D)):
    """Face embedding rotated theta degrees from enrolment towards DRIFT (beard, haircut)."""
    th = np.radians(theta_deg)
    base = np.cos(th) * A + np.sin(th) * DRIFT
    return _unit(base[None] + RNG.normal(0, noise, (n, D))).astype(np.float32)


def test_adapter_rules():
    anchors = sample(0, 20)
    other = {"someone": _unit(RNG.normal(0, 1, (20, D))).astype(np.float32)}
    ad = FaceAdapter()
    none = np.zeros((0, D), np.float32)
    e = sample(20)[0]
    assert not ad.consider("me", e, anchors, none, other, 1.0, live=False, t=0)      # liveness not passed
    assert not ad.consider("me", e, anchors, none, other, 0.3, live=True, t=0)       # poor frame
    assert ad.consider("me", e, anchors, none, other, 1.0, live=True, t=0)
    assert not ad.consider("me", sample(20)[0], anchors, e[None], other, 1.0, True, t=10)   # once a minute
    assert not ad.consider("me", e, anchors, e[None], other, 1.0, True, t=ADAPT_EVERY_S + 1)  # adds nothing new
    stranger = _unit(RNG.normal(0, 1, D)).astype(np.float32)
    assert not ad.consider("me", stranger, anchors, none, other, 1.0, True, t=1e6)  # a different person
    twin = {"twin": sample(5, 20)}                                                    # someone very similar
    assert not FaceAdapter().consider("me", sample(5)[0], anchors, none, twin, 1.0, True, t=0)


def test_gradual_change_is_followed_but_not_beyond_the_anchor_limit(tmp_path):
    store = ProfileStore(tmp_path / "profiles")
    p = store.create("Gaurav", "operator")
    store.set_face(p.id, sample(0, 20))
    frozen = {p.id: store.faces[p.id].copy()}
    ad, t = FaceAdapter(), 0.0
    for theta in range(0, 76, 3):                    # weeks of a beard growing: ~75 degrees in total
        e = sample(theta)[0]
        res = identify(e, store.faces)
        if res.user == p.id and ad.consider(p.id, e, store.anchors[p.id], store.adaptive.get(p.id, np.zeros((0, D))),
                                             store.faces, 1.0, True, t):
            anchor_score = float(np.sort(store.anchors[p.id] @ e)[::-1][:3].mean())
            assert anchor_score >= ADAPT_MIN_ANCHOR
            store.add_face_sample(p.id, e, res.score)
        t += ADAPT_EVERY_S + 1
    final = sample(75)[0]
    assert identify(final, frozen).user is None                # without adaptation: locked out
    assert identify(final, store.faces).user == p.id           # with adaptation: still recognised
    assert 0 < len(store.adaptive[p.id]) <= 10
    again = ProfileStore(tmp_path / "profiles")                # survives a restart (database)
    assert identify(final, again.faces).user == p.id
    again.set_face(p.id, sample(75, 20))                       # re-enrolment starts fresh
    assert p.id not in again.adaptive and len(again.faces[p.id]) == 20
