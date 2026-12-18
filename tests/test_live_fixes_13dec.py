"""Fixes from the 12 Dec 13:31-16:12 live session (logs/session_20261212_133112.jsonl)."""
import math
import time

import numpy as np

from canvas_app.core.profiles import Profile
from canvas_app.fusion.types import Decision, Target
from canvas_app.learning.recognizer import GestureRecognizer, path_length
from canvas_app.server.runtime import FACE_GUEST_FRAMES, Pending, Runtime
from canvas_app.speech.service import SpeechService
from canvas_app.speech.understanding import SpeechUnderstanding
from tests.test_runtime import kinds, make_rt, point_at, run, speech
from tests.test_speech_understanding import CMDS, TGTS, FakeLLM, tr


# ------------------------------------------------------------------ a "yes" must be said, and said after the question
def test_thank_you_is_never_a_yes():
    su = SpeechUnderstanding(CMDS, FakeLLM({"intent": "confirm", "command": "none", "command_confidence": 0.95,
                                            "target_mode": "none", "targets": [], "reply": ""}))
    assert su.interpret(tr("Thank you."), TGTS, pending_question=True).intent != "confirm"
    assert su.interpret(tr("absolutely, please do"), TGTS, pending_question=True).intent == "confirm"


def test_quiet_thank_you_is_dropped_as_noise():
    assert SpeechService.quiet_filler("Thank you.", -54.8)        # 12 Dec: conf 0.71, passed the filler check
    assert not SpeechService.quiet_filler("Thank you.", -30.0)    # said by the user, close to the mic
    assert not SpeechService.quiet_filler("Okay.", -54.8)         # could be a real answer: not filtered here


def _confirm_open(rt, now):
    dec = Decision("confirm", "test", None, None, [], {}, {}, 0, 0, 0, 0, now)
    from canvas_app.fusion.types import Candidate
    rt.pending = Pending("confirm", dec, [Candidate("remove", "egt_2")], now, now + 10.0)


def test_speech_said_before_the_question_does_not_answer_it(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    now = time.perf_counter()
    _confirm_open(rt, now)
    early = speech("yes", intent="confirm")
    early.t_start, early.t_end = now - 1.4, now - 0.1           # ended before the sheet opened
    rt.inject_speech(early)
    run(rt, 0.2)
    assert rt.pending is not None and rt.work.status["egt_2"] != "removed"
    late = speech("yes", intent="confirm")
    late.t_start, late.t_end = now + 0.05, now + 0.4
    rt.inject_speech(late)
    run(rt, 0.2)
    assert rt.pending is None and rt.work.status["egt_2"] == "removed"


# ------------------------------------------------------------------ Face ID: no flipping to Guest and back
def _face_rt(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    rt.store.touch = lambda *a, **k: None
    rt.load_user_gaze = lambda *a, **k: None
    rt.start_liveness = lambda: None
    rt.store.profiles["gaurav"] = Profile("gaurav", "Gaurav", "operator")
    rt.store.faces = {"gaurav": np.zeros((3, 4), np.float32)}
    return rt


def _identify_as(monkeypatch, user, score):
    import canvas_app.security.face_id as fid
    monkeypatch.setattr(fid, "identify", lambda emb, faces: fid.MatchResult(user, score, 0.0, {"gaurav": score}))


def test_signed_in_user_is_kept_while_seen_a_little_worse(tmp_path, monkeypatch):
    rt = _face_rt(tmp_path, monkeypatch)
    _identify_as(monkeypatch, "gaurav", 0.6)
    for _ in range(3):
        rt._identify_step(np.zeros(4, np.float32), time.perf_counter())
    assert rt.user.id == "gaurav"
    _identify_as(monkeypatch, None, 0.36)                         # below accept (0.45), above keep (0.30)
    for _ in range(30):
        rt._identify_step(np.zeros(4, np.float32), time.perf_counter())
    assert rt.user.id == "gaurav"
    _identify_as(monkeypatch, None, 0.1)                          # really someone else / nobody known
    for _ in range(FACE_GUEST_FRAMES - 1):
        rt._identify_step(np.zeros(4, np.float32), time.perf_counter())
    assert rt.user.id == "gaurav"
    rt._identify_step(np.zeros(4, np.float32), time.perf_counter())
    assert rt.user.id == "guest"


def test_relaxed_keep_only_shortly_after_a_full_match(tmp_path, monkeypatch):
    """Security review 18 Dec: someone else scoring >= 0.30 must not inherit the session forever."""
    from canvas_app.server.runtime import FACE_KEEP_WINDOW_S
    rt = _face_rt(tmp_path, monkeypatch)
    t = 1000.0
    _identify_as(monkeypatch, "gaurav", 0.6)
    for i in range(3):
        rt._identify_step(np.zeros(4, np.float32), t + i * 0.2)
    assert rt.user.id == "gaurav"
    _identify_as(monkeypatch, None, 0.36)                         # weak, but within the window: kept
    for i in range(30):
        rt._identify_step(np.zeros(4, np.float32), t + 1 + i * 0.2)
    assert rt.user.id == "gaurav"
    later = t + FACE_KEEP_WINDOW_S + 5                            # no full match for longer than the window
    for i in range(FACE_GUEST_FRAMES):
        rt._identify_step(np.zeros(4, np.float32), later + i * 0.2)
    assert rt.user.id == "guest"


def test_face_check_is_never_inherited_and_sign_off_needs_a_full_match(tmp_path, monkeypatch):
    """Security review 13 Dec: the relaxed keep-score must not unlock privileged actions."""
    rt = _face_rt(tmp_path, monkeypatch)
    rt.opts.camera = True
    rt._set_user(rt.store.profiles["gaurav"], 0.6)
    rt.user_live = True
    from canvas_app.server.runtime import GUEST
    rt._set_user(GUEST, 0.1)
    rt._set_user(rt.store.profiles["gaurav"], 0.6)
    assert not rt.user_live                                       # back after Guest: face check again
    rt.user_live = True
    rt._face_last_seen = time.perf_counter()
    _identify_as(monkeypatch, None, 0.36)                          # kept on screen, but a weak match
    rt._strict_seen_t = -math.inf
    rt._identify_step(np.zeros(4, np.float32), time.perf_counter())
    assert rt.user.id == "gaurav" and not rt.operator_verified
    _identify_as(monkeypatch, "gaurav", 0.6)                       # full-strength match
    rt._identify_step(np.zeros(4, np.float32), time.perf_counter())
    assert rt.operator_verified


# ------------------------------------------------------------------ gestures
class _Always:
    """A model that always says `label` with high confidence."""

    def __init__(self, classes, label):
        self.out = np.full(len(classes), -10.0)
        self.out[classes.index(label)] = 10.0

    def __call__(self, feats):
        return self.out, None


def _hand(x, y):
    pts = np.zeros((21, 2), np.float32)
    pts[0] = (x, y + 0.15)                  # wrist
    pts[9] = (x, y + 0.05)                  # middle knuckle: hand length 0.1
    pts[5] = (x - 0.02, y + 0.05)
    pts[8] = (x, y)                         # index tip
    return pts


def _feed(rec, path, t0=0.0, fps=30.0):
    from canvas_app.learning.live_eval import _Hand
    out = []
    for i, (x, y) in enumerate(path):
        out += rec.update([_Hand("right", _hand(x, y))], t0 + i / fps)
    return out


def _rec(label):
    from canvas_app.common.vocabulary import ALL_CLASSES
    classes = list(ALL_CLASSES)
    return GestureRecognizer.from_runner(_Always(classes, label), classes, 1.0, 0.5, aspect=1.0)


def test_loop_needs_a_moving_fingertip():
    """12 Dec: a still pointing finger fired "loop" (0.98) and inspected the wrong part."""
    still = [(0.5, 0.5)] * 45
    assert not _feed(_rec("loop"), still)
    circle = [(0.5 + 0.05 * math.cos(a), 0.5 + 0.05 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 45)]
    ev = _feed(_rec("loop"), circle)
    assert ev and ev[0].label == "loop"


def test_still_hand_does_not_swipe_but_a_flick_does():
    assert not _feed(_rec("swipe_left"), [(0.5, 0.5)] * 40)
    flick = [(0.5, 0.5)] * 20 + [(0.5 - 0.02 * i, 0.5) for i in range(1, 16)]
    assert _feed(_rec("swipe_left"), flick)
    assert _feed(_rec("fist"), [(0.5, 0.5)] * 40)                 # static gestures are not affected


def test_fist_needs_the_hand_up_in_view():
    """17 Dec: strangers' hands resting at the bottom edge of the picture were read as fist."""
    rec = _rec("fist")
    assert not _feed(rec, [(0.5, 0.80)] * 40)                     # wrist at 0.95 of the image height
    assert rec.rejected_low > 0
    assert _feed(_rec("fist"), [(0.5, 0.55)] * 40)                # wrist at 0.70: a deliberate fist
    assert _feed(_rec("peace"), [(0.5, 0.80)] * 40)               # other poses are not affected


def test_path_length_skips_lost_frames():
    pts = [_hand(0.5, 0.5), np.full((21, 2), np.nan, np.float32), _hand(0.6, 0.5)]
    assert abs(path_length(pts, 1.0, 0.1, "wrist") - 1.0) < 1e-6


def test_small_lit_part_beats_the_big_part_behind_it():
    tg = [Target("hpt", "HP turbine", 0.43, 0.47, 0.09), Target("egt_2", "EGT probe 2", 0.43, 0.44, 0.02),
          Target("blade_1", "Fan blade 1", 0.2, 0.2, 0.03), Target("blade_2", "Fan blade 2", 0.24, 0.2, 0.03)]
    assert Runtime._lit_wins("egt_2", {"hpt": 0.7, "egt_2": 0.3}, tg)
    assert not Runtime._lit_wins("blade_1", {"blade_2": 0.55, "blade_1": 0.45}, tg)   # same size: may ask
    assert not Runtime._lit_wins("egt_2", {"egt_2": 0.9}, tg)


# ------------------------------------------------------------------ "it" = the part just worked on
def test_replace_it_after_removing_means_that_part(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    rt.inject_speech(speech("remove EGT probe 2", {"remove": 0.95}, {"egt_2": 0.97}))
    run(rt)
    assert rt.work.status["egt_2"] == "removed"
    rt.inject_speech(speech("now replace it", {"replace": 0.95}, None, mode="pointed"))
    ev = run(rt)
    dec = kinds(ev, "decision")[-1]
    assert dec["reason"] != "which part?" and dec["best"]["target"] == "egt_2", dec
    assert dec["info"]["referent"] == "egt_2"


def test_pointing_still_beats_the_last_part(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    rt.inject_speech(speech("inspect EGT probe 2", {"inspect": 0.95}, {"egt_2": 0.97}))
    run(rt)
    point_at(rt, "bolt_4")
    rt.inject_speech(speech("mark this", {"mark": 0.95}, None, mode="pointed", deictic=time.perf_counter() - 0.2))
    ev = run(rt)
    assert kinds(ev, "action")[-1]["target"] == "bolt_4"


def test_naming_the_part_answers_which_part_without_the_llm():
    llm = FakeLLM({"intent": "choice", "command": "none", "command_confidence": 0.9, "target_mode": "none",
                   "targets": [], "reply": ""})
    su = SpeechUnderstanding(CMDS, llm)
    r = su.interpret(tr("now remove blade 7"), TGTS, pending_question=True)
    assert r.target_probs == {"blade_7": 1.0} and r.source == "keywords-fast" and llm.calls == 0


# ------------------------------------------------------------------ the job survives a restart
def test_work_order_is_saved_and_resumed(tmp_path, monkeypatch):
    import canvas_app.core.profiles as profiles
    from canvas_app.server.runtime import RuntimeOptions
    monkeypatch.setattr(profiles, "PROFILE_DIR", tmp_path / "profiles")
    job = tmp_path / "workorder.json"
    rt = Runtime(RuntimeOptions(camera=False, speech=False, log=False, job_file=job))
    assert not rt.job_resumed
    for cmd in ("inspect", "remove"):
        rt.ui_command(cmd, "egt_2")
    run(rt, 0.2)
    rt.work.add_note("egt_2", "tip burnt", "Varun")
    rt.save_job()
    again = Runtime(RuntimeOptions(camera=False, speech=False, log=False, job_file=job))
    assert again.job_resumed
    assert again.work.status["egt_2"] == "removed" and again.work.step == rt.work.step
    assert again.work.notes[-1]["text"] == "tip burnt" and again.work.id == rt.work.id
    again.work.execute("undo", None, "Varun")                    # undo still works after the restart
    assert again.work.status["egt_2"] != "removed"
    job.write_text("{broken", encoding="utf-8")                  # damaged file: fresh job, no crash
    fresh = Runtime(RuntimeOptions(camera=False, speech=False, log=False, job_file=job))
    assert not fresh.job_resumed and fresh.work.status["egt_2"] == "faulty"


# ------------------------------------------------------------------ Nova can explain the app's last decision
def test_nova_knows_why_the_app_asked(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    rt.inject_speech(speech("inspect", {"inspect": 0.95}, None, mode="none"))
    run(rt, 0.9)
    facts = rt._facts()
    assert "Last decision of the app" in facts and "asked which part" in facts and '"inspect"' in facts
    from canvas_app.assistant.chat import decision_text
    assert "paused" in decision_text({"kind": "ignore", "reason": "system is off", "info": {}})
    assert decision_text(None) == ""


# ------------------------------------------------------------------ Jarvis: a job goes on after each "yes"
def test_agent_job_carries_on_after_each_yes(tmp_path, monkeypatch):
    from tests.test_runtime import drain
    rt = make_rt(tmp_path, monkeypatch)
    rt.start_liveness = lambda: None
    now = time.perf_counter()
    req = "can you fix the hot EGT probe for me"
    assert rt._agent_step("egt_2", req, now).startswith("Done:")          # inspect: safe, just done
    assert rt._agent_step("egt_2", req, now).startswith("Waiting")        # remove: needs the user's OK
    assert rt.pending.followup == ("egt_2", req)
    drain(rt)
    said = []
    for _ in range(3):                                                    # yes to remove, replace, tighten
        rt._resolve_confirm(True, "voice")
        said += [e["text"] for e in kinds(drain(rt), "assistant")]
    assert rt.work.status["egt_2"] == "replaced" and rt.work.current_step("egt_2")["command"] == "complete"
    assert "replace EGT probe 2, say yes" in said[0] and "tighten EGT probe 2, say yes" in said[1]
    assert "sign-off" in said[2] and rt.pending is None                   # a guest can't sign off: it stops
