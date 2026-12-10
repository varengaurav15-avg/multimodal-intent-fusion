"""New-face offer, one-minute gesture setup and personal prototypes that follow the model."""
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from synthetic import make_dataset  # noqa: E402

from canvas_app.common.vocabulary import ALL_CLASSES
from canvas_app.security import onboarding as O


def _face(seed):
    v = np.random.default_rng(seed).normal(0, 1, 512)
    return v / np.linalg.norm(v)


def _watch(w, emb, t0, seconds, identified=False, busy=False, step=0.2):
    offers = []
    for i in range(int(seconds / step)):
        noisy = emb + np.random.default_rng(i).normal(0, 0.01, emb.shape)
        o = w.observe(noisy, identified, t0 + i * step, busy=busy)
        if o:
            offers.append(o)
    return offers


def test_new_face_is_offered_setup_once():
    w = O.StrangerWatch()
    a, b = _face(1), _face(2)
    assert _watch(w, a, 0.0, 2.5) == []                    # not yet: needs 3 s in view
    w.reset()
    offers = _watch(w, a, 10.0, 4.0)
    assert len(offers) == 1 and offers[0]["offer"] == "setup" and offers[0]["estimated_seconds"] < 120
    assert _watch(w, a, 20.0, 5.0) == []                   # same face: never asked twice
    assert len(_watch(w, b, 30.0, 4.0)) == 1               # a different stranger is asked
    c = _face(3)
    assert _watch(w, c, 40.0, 5.0, identified=True) == []  # known people are never asked
    assert _watch(w, c, 50.0, 5.0, busy=True) == []        # nor during enrolment / calibration
    # glimpses with long gaps never add up to 3 s
    assert [w.observe(c, False, 60.0 + 1.5 * i) for i in range(6)] == [None] * 6


def test_setup_plan_is_short_and_uses_frozen_classes():
    plan = O.setup_plan("left")
    labels = [s["label"] for s in plan["steps"]]
    assert set(labels) <= set(ALL_CLASSES) and "none" not in labels
    assert all(s["takes"] == 2 and s["hand"] == "left" and s["instruction"] for s in plan["steps"])
    assert plan["estimated_seconds"] <= 90


def test_take_feedback_is_friendly_and_never_an_error():
    assert O.take_feedback("loop", "loop", True)["match"] is True
    miss = O.take_feedback("loop", None, True)
    assert miss["match"] is False and "Saved" in miss["message"]
    other = O.take_feedback("loop", "wave", True)
    assert "wave" in other["message"] and "Saved" in other["message"]
    assert O.take_feedback("loop", None, False)["match"] is None


def _runtime(tmp_path, monkeypatch):
    import canvas_app.core.profiles as profiles
    import canvas_app.recording.recorder as recorder
    from canvas_app.server.runtime import Runtime, RuntimeOptions
    monkeypatch.setattr(profiles, "PROFILE_DIR", tmp_path / "profiles")
    monkeypatch.setattr(recorder, "CLIP_DIR", tmp_path / "clips")
    return Runtime(RuntimeOptions(camera=False, speech=False, log=False))


def test_runtime_emits_new_face_for_a_stranger(tmp_path, monkeypatch):
    rt = _runtime(tmp_path, monkeypatch)
    face = _face(7)
    for i in range(20):
        rt._identify_step(face, i * 0.2)
    events = []
    while not rt.events.empty():
        events.append(rt.events.get_nowait())
    assert [e["type"] for e in events].count("new_face") == 1
    assert rt.user.id == "guest"


def test_personal_prototypes_are_rebuilt_for_a_new_model(tmp_path, monkeypatch):
    from canvas_app.learning.recognizer import GestureRecognizer
    rt = _runtime(tmp_path, monkeypatch)
    make_dataset(tmp_path / "clips", users=1, per_class=2)   # user "U0", 2 takes per gesture
    rng = np.random.default_rng(0)
    proj = rng.normal(0, 1, (32 * 21 * 5, 16))
    rec = GestureRecognizer.from_runner(lambda f: (np.zeros(len(ALL_CLASSES)), f.reshape(-1) @ proj),
                                        ALL_CLASSES, 1.0, 0.7)
    rec.model_path = tmp_path / "model.onnx"
    rec.model_path.write_bytes(b"v1")
    rt.recognizer = rec
    path = rt.store.path("U0", "gesture_protos.npz")
    rt._load_user_gestures("U0")
    assert path.is_file() and rec.prototypes is not None
    assert not rt._protos_stale("U0", path)
    earlier = time.time() - 60                                # model retrained after the prototypes:
    os.utime(path, (earlier, earlier))                        # their embeddings are now invalid
    for clip in (tmp_path / "clips").rglob("*.npz"):
        os.utime(clip, (earlier - 60, earlier - 60))
    assert rt._protos_stale("U0", path)
    rt._load_user_gestures("U0")
    assert not rt._protos_stale("U0", path)
    assert not rt._protos_stale("nobody", rt.store.path("nobody", "gesture_protos.npz"))


def test_setup_api(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import canvas_app.core.profiles as profiles
    from canvas_app.server.app import create_app
    from canvas_app.server.runtime import RuntimeOptions
    monkeypatch.setattr(profiles, "PROFILE_DIR", tmp_path / "profiles")
    app = create_app(RuntimeOptions(camera=False, speech=False, log=False))
    with TestClient(app) as c:
        plan = c.get("/api/setup/plan", params={"hand": "right"}).json()
        assert len(plan["steps"]) == len(O.QUICK_SETUP_GESTURES)
        assert c.get("/api/setup/plan", params={"hand": "both"}).status_code == 400
        assert c.post("/api/gestures/enroll").status_code == 400          # guest: Face ID first
