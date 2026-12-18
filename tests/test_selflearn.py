"""Self-learning (canvas_app/selflearn): memory, misheard words, outcomes + gesture clips, nightly rules."""
import json
from types import SimpleNamespace

import numpy as np

from canvas_app.selflearn import nightly
from canvas_app.selflearn.memory import FORGET_RE, NovaMemory
from canvas_app.selflearn.tracker import SETTLE_S, OutcomeTracker, person_id
from canvas_app.selflearn.words import MIN_COUNT, MIN_COUNT_HIGH, WordLearner, swaps
from canvas_app.speech import understanding


# ---------------------------------------------------------------- Nova's memory
def test_memory_keeps_facts_per_person_across_restarts(tmp_path):
    p = tmp_path / "memory.json"
    m = NovaMemory(p)
    assert m.remember("varun", "lives in Bengaluru").startswith("Done")
    m.remember("varun", "Lives in   Bengaluru")                       # same fact: not twice
    m.remember("", "the hangar door sticks", shared=True)
    again = NovaMemory(p)
    facts = again.facts("varun", "Varun")
    assert facts.lower().count("lives in bengaluru") == 1 and "hangar door sticks" in facts   # newest wording kept
    assert "Bengaluru" not in again.facts("pavan")                     # someone else's memory is not shown
    assert again.forget("varun", "bengaluru").startswith("Done: forgot 1")
    assert "Bengaluru" not in NovaMemory(p).facts("varun")


def test_a_guests_memory_lasts_one_visit_and_is_never_written(tmp_path):
    p = tmp_path / "memory.json"
    m = NovaMemory(p)
    assert "for this visit" in m.remember("guest", "my name is Sam")
    assert "Sam" in m.facts("guest")
    assert not p.exists()
    m.new_guest()
    assert m.facts("guest") == ""


def test_memory_survives_a_damaged_file_and_only_forgets_when_asked(tmp_path):
    p = tmp_path / "memory.json"
    p.write_text("{not json", encoding="utf-8")
    assert NovaMemory(p).facts("x") == ""
    assert FORGET_RE.search("please forget my city") and not FORGET_RE.search("what's my city?")


# ---------------------------------------------------------------- misheard words
VOCAB = {"tighten", "inspect", "remove", "bolt", "blade", "fan", "probe", "egt", "reset"}


def test_swaps_finds_the_one_word_that_changed():
    assert swaps("titan bolt 4", "tighten bolt 4") == [("titan", "tighten")]
    assert swaps("please inspect blade 7", "inspect blade 7") == []


def test_a_repeated_fix_is_learned_after_enough_repeats_and_applied(tmp_path):
    applied = {}
    w = WordLearner(VOCAB, high_words={"tighten"}, path=tmp_path / "w.json", apply=applied.update)
    for i in range(MIN_COUNT_HIGH):
        w.failed("tieton bolt 4", 10.0 * i, "u")
        new = w.succeeded("tighten bolt 4", 10.0 * i + 3, "u")
    assert new == [("tieton", "tighten")] and applied == {"tieton": "tighten"}
    assert WordLearner(VOCAB, path=tmp_path / "w.json").learned == {"tieton": "tighten"}   # kept on disk
    understanding.set_learned_misheard({"tieton": "tighten"})
    try:
        assert understanding.fix_misheard("Tieton bolt 4") == "Tighten bolt 4"
        assert understanding.fix_misheard("titan bolt 4") == "tighten bolt 4"      # built-in list still works
    finally:
        understanding.set_learned_misheard({})
    assert understanding.fix_misheard("tieton bolt 4") == "tieton bolt 4"


def test_word_learning_is_careful():
    w = WordLearner(VOCAB, high_words={"remove"})
    for i in range(MIN_COUNT):
        w.failed("inspectt blade 7", 100.0 * i, "u")
        w.succeeded("inspect blade 7", 100.0 * i + 30, "u")             # too late to be a repeat
    assert w.learned == {}
    for i in range(MIN_COUNT):
        w.failed("frizzle blade 7", 100.0 * i, "a")
        w.succeeded("inspect blade 7", 100.0 * i + 2, "b")              # someone else said it
    assert w.learned == {}
    for i in range(10):
        w.failed("recess the job", 100.0 * i, "u")
        w.succeeded("reset the job", 100.0 * i + 2, "u")               # never onto technician-only words
    assert w.learned == {}
    for i in range(MIN_COUNT):
        w.failed("inspekt blade 7", 100.0 * i, "u")
        w.succeeded("inspect blade 7", 100.0 * i + 2, "u")
    assert w.learned == {"inspekt": "inspect"}                          # a safe word: 3 repeats are enough


# ---------------------------------------------------------------- outcomes and gesture clips
def dec(kind, best="remove:blade_7", ranked=("remove:blade_7", "remove:blade_8"), episode=1, reason="", extra=None):
    cands = [{"key": k, "command": k.split(":")[0], "target": k.split(":")[1],
              "p": {"voice": 0.5, "gesture": 0.3}, "friction": 0.1, "score": 0.5} for k in ranked]
    return {"episode": episode, "kind": kind, "reason": reason, "best": cands[0] if best else None,
            "ranked": cands, "extra": extra or {}}


INFO = {"speech": None, "evidence": {"voice": {"quality": 0.9, "tgt": {"blade_7": 0.8}},
                                     "gesture": {"quality": 0.8, "tgt": {"blade_7": 0.6}}}}


def swipe(n=20):
    frames = [np.random.default_rng(i).random((21, 3)).astype(np.float32) for i in range(n)]
    return SimpleNamespace(label="swipe_down", source="model", frames=frames, times=[i / 30 for i in range(n)],
                           hand="right", aspect=4 / 3)


def tracker(tmp_path):
    seen = []
    return OutcomeTracker(tmp_path, {"swipe_down": "remove", "loop": "inspect"},
                          on_learned=lambda k, d: seen.append((k, d))), seen


def test_an_action_not_undone_becomes_a_training_clip_and_an_outcome(tmp_path):
    t, seen = tracker(tmp_path)
    t.on_decision(dec("execute"), INFO, swipe(), "varun", 100.0)
    t.tick(100.0 + SETTLE_S - 1)
    assert t.stats["right"] == 0                                      # not settled yet
    t.tick(100.0 + SETTLE_S + 1)
    clips = list((tmp_path / "data" / "clips" / "auto_varun" / "swipe_down").glob("*.npz"))
    assert len(clips) == 1 and seen[-1][0] == "clip"
    z = np.load(clips[0])
    assert z["landmarks"].shape == (20, 21, 3) and str(z["label"]) == "swipe_down" and str(z["handedness"]) == "Right"
    row = json.loads((tmp_path / "data" / "learned" / "outcomes.jsonl").read_text().splitlines()[0])
    assert row["gt_key"] == "remove:blade_7" and row["participant"] == "varun"


def test_an_undone_gesture_becomes_a_none_clip_and_no_outcome(tmp_path):
    t, _ = tracker(tmp_path)
    t.on_decision(dec("execute"), INFO, swipe(), "guest", 100.0)
    t.on_event("action", {"command": "undo", "ok": True}, 104.0)
    assert t.stats == {"right": 0, "wrong": 1, "outcomes": 0, "clips": 0, "none_clips": 1}
    assert list((tmp_path / "data" / "clips" / f"auto_{person_id('guest')}" / "none").glob("*.npz"))
    assert not (tmp_path / "data" / "learned" / "outcomes.jsonl").exists()


def test_a_chosen_option_is_the_right_answer_and_a_no_is_wrong(tmp_path):
    t, _ = tracker(tmp_path)
    t.on_decision(dec("clarify", episode=7), INFO, None, "varun", 10.0)
    t.on_event("pending", {"state": "chosen", "episode": 7, "index": 1,
                           "options": [{"command": "remove", "target": "blade_7"},
                                       {"command": "remove", "target": "blade_8"}]}, 12.0)
    t.tick(12.0 + SETTLE_S + 1)
    row = json.loads((tmp_path / "data" / "learned" / "outcomes.jsonl").read_text().splitlines()[0])
    assert row["gt_key"] == "remove:blade_8"
    t.on_decision(dec("confirm", episode=8), INFO, swipe(), "varun", 50.0)
    t.on_event("pending", {"state": "cancelled", "episode": 8}, 52.0)
    assert t.stats["wrong"] == 1 and t.stats["none_clips"] == 1


def test_nothing_is_written_without_a_folder_and_canned_gestures_are_not_kept(tmp_path):
    t = OutcomeTracker(None, {"swipe_down": "remove"})
    t.on_decision(dec("execute"), INFO, swipe(), "varun", 0.0)
    t.tick(100.0)
    assert t.stats["right"] == 1 and t.stats["clips"] == 0
    t2, _ = tracker(tmp_path)
    canned = swipe()
    canned.source = "canned"
    t2.on_decision(dec("execute"), INFO, canned, "varun", 0.0)
    t2.tick(100.0)
    assert not (tmp_path / "data" / "clips").exists()


def test_a_failed_command_and_its_repeat_reach_the_word_learner(tmp_path):
    words = WordLearner(VOCAB)
    t = OutcomeTracker(None, {}, words=words)
    for i in range(MIN_COUNT):
        t.on_decision(dec("ignore", best=None, reason="signal too weak", episode=i), dict(INFO, speech="inspekt blade 7"),
                      None, "u", 100.0 * i)
        t.on_decision(dec("execute", ranked=("inspect:blade_7",), episode=100 + i), dict(INFO, speech="inspect blade 7"),
                      None, "u", 100.0 * i + 3)
    assert words.learned == {"inspekt": "inspect"}


# ---------------------------------------------------------------- nightly: only better models go live
def test_nightly_promotes_only_a_model_that_is_better_on_strangers():
    live = {"recall": 0.854, "precision": 0.963, "ignored": 0.879}
    assert nightly.better({"recall": 0.87, "precision": 0.962, "ignored": 0.885}, live)
    assert not nightly.better({"recall": 0.95, "precision": 0.94, "ignored": 0.90}, live)   # precision dropped
    assert not nightly.better(dict(live), live)                                            # not better


def test_live_outcomes_train_the_weight_network(tmp_path):
    from canvas_app.fusion.learned_weights import samples_from_trials
    from canvas_app.learning.train_weights import load_live
    t, _ = tracker(tmp_path)
    t.on_decision(dec("execute"), INFO, None, "varun", 0.0)
    t.tick(100.0)
    (tmp_path / "data" / "learned" / "outcomes.jsonl").open("a").write("{broken\n")
    rows = load_live(tmp_path / "data" / "learned" / "outcomes.jsonl")
    s = samples_from_trials(rows)
    assert len(s) == 1 and s[0]["gt"] == 0 and s[0]["participant"] == "varun"
