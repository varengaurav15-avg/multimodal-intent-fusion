"""Point to lock: hold the finger on a part and it stays the target while the hand forms a gesture."""
import time

from canvas_app.fusion.types import Target
from canvas_app.perception.lock import PointLock, part_under
from canvas_app.server.runtime import GestureInput, PointerSample, default_targets

from tests.test_runtime import kinds, make_rt, run, speech

TG = [Target("a", "A", 0.30, 0.5, r=0.02), Target("b", "B", 0.40, 0.5, r=0.02),
      Target("hidden", "H", 0.6, 0.5, r=0.02, selectable=False)]


def feed(lock, t0, t1, point, pointing=True, dt=0.033):
    out, t = [], t0
    while t <= t1 + 1e-9:
        ev = lock.update(t, point, pointing, TG)
        if ev:
            out.append((round(t, 2), ev, lock.part))
        t += dt
    return out


def test_part_under_is_generous_but_not_for_hidden_parts():
    assert part_under((0.33, 0.5), TG) == "a"            # 0.03 off a small part still counts
    assert part_under((0.35, 0.5), TG) is None            # halfway between two parts: neither
    assert part_under((0.6, 0.5), TG) is None             # hidden behind another part
    assert part_under(None, TG) is None


def test_small_part_in_front_of_a_big_one_wins():
    tg = [Target("fan_case", "Fan case", 0.5, 0.5, r=0.25), Target("blade_7", "Fan blade 7", 0.58, 0.5, r=0.015)]
    assert part_under((0.59, 0.5), tg) == "blade_7"       # on the blade: the blade, not the case behind it
    assert part_under((0.45, 0.5), tg) == "fan_case"      # elsewhere on the case
    assert part_under((0.80, 0.5), tg) is None            # big parts get only a small margin (was 1.8 x r)


def test_dwell_locks_and_gesturing_keeps_the_lock():
    lk = PointLock()
    assert feed(lk, 0.0, 0.5, (0.30, 0.5)) == [] and lk.part is None
    assert lk.progress(0.5)[0] == "a" and 0.7 < lk.progress(0.5)[1] < 0.9
    assert feed(lk, 0.533, 0.7, (0.30, 0.5))[0][1:] == ("locked", "a")
    # forming a loop / peace: the cursor drifts onto part b, but the hand is not pointing
    assert feed(lk, 0.8, 3.0, (0.40, 0.5), pointing=False) == [] and lk.part == "a"


def test_jitter_off_the_part_does_not_restart_the_dwell():
    lk = PointLock()
    feed(lk, 0.0, 0.3, (0.30, 0.5))
    feed(lk, 0.333, 0.4, (0.36, 0.5))                     # 0.1 s off the part
    assert feed(lk, 0.433, 0.65, (0.30, 0.5))[0][1:] == ("locked", "a")


def test_switch_to_another_part_and_release_on_empty_space():
    lk = PointLock()
    feed(lk, 0.0, 0.7, (0.30, 0.5))
    assert lk.part == "a"
    assert feed(lk, 1.0, 1.4, (0.40, 0.5)) == [] and lk.part == "a"      # passing over b quickly
    # moving a lock takes MOVE_FACTOR x the dwell (19 Dec): 1.02 s on b
    assert feed(lk, 1.433, 2.2, (0.40, 0.5))[0][1:] == ("locked", "b")
    assert feed(lk, 2.3, 3.3, (0.9, 0.9)) == [] and lk.part == "b"       # brief point at nothing
    assert feed(lk, 3.333, 4.0, (0.9, 0.9))[0][1:] == ("released", None)


def hold_point(rt, target_id, seconds=0.9, drift_to=None, drift_s=0.6):
    """Point at a part, then (optionally) drift the cursor while forming a gesture (not pointing)."""
    tgt = next(t for t in default_targets() if t.id == target_id)
    now = time.perf_counter()
    t0 = now - seconds - (drift_s if drift_to else 0.0)
    n = int(seconds / 0.033)
    for k in range(n):
        rt.inject_sample(PointerSample(t0 + k * 0.033, (tgt.x, tgt.y), True, None, 0.0, 0.0, True, True))
    if drift_to:
        d = next(t for t in default_targets() if t.id == drift_to)
        for k in range(int(drift_s / 0.033)):
            rt.inject_sample(PointerSample(t0 + seconds + k * 0.033, (d.x, d.y), False, None, 0.0, 0.0, True, True))


def test_gesture_after_pointing_acts_on_the_locked_part(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    hold_point(rt, "blade_7", drift_to="blade_9")
    assert rt.lock.part == "blade_7"
    assert any(e["part"] == "blade_7" for e in kinds(run(rt, 0.05), "lock"))
    rt.inject_gesture(GestureInput("loop", 0.95, "right", time.perf_counter(), "model"))
    ev = run(rt)
    dec = kinds(ev, "decision")[-1]
    assert dec["kind"] == "execute" and dec["best"]["target"] == "blade_7", dec
    assert dec["info"]["locked"] == "blade_7"
    assert rt.work.selected == "blade_7"
    assert rt.snapshot()["lock"]["part"] == "blade_7"


def test_command_without_a_part_uses_the_lock_but_a_named_part_wins(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    hold_point(rt, "bolt_4")
    rt.inject_speech(speech("mark it", {"mark": 0.95}, None, mode="none"))
    ev = run(rt)
    act = kinds(ev, "action")[-1]
    assert act["command"] == "mark" and act["target"] == "bolt_4"
    rt.inject_speech(speech("inspect fan blade seven", {"inspect": 0.95}, {"blade_7": 0.97}))
    ev = run(rt)
    dec = kinds(ev, "decision")[-1]
    assert dec["kind"] == "execute" and dec["best"]["target"] == "blade_7", dec      # no "inputs disagree"
    assert rt.lock.part == "bolt_4"


def test_no_lock_in_test_mode(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    rt.mode = "test"
    hold_point(rt, "blade_7")
    assert rt.lock.part is None


def test_sticky_hover_does_not_flicker_between_neighbouring_blades():
    """12 Dec trace: blades ~0.04 apart, cursor wobble ~0.035 -> the hovered blade changed every 0.27 s."""
    import math
    import random
    from canvas_app.fusion.types import Target
    from canvas_app.perception.lock import StickyHover, part_under
    ring = [Target(f"blade_{i + 1}", f"Fan blade {i + 1}", 0.5 + 0.12 * math.cos(2 * math.pi * i / 18),
                   0.5 + 0.12 * math.sin(2 * math.pi * i / 18), 0.012) for i in range(18)]
    aim = (ring[6].x, ring[6].y)
    rnd = random.Random(1)
    pts = [(aim[0] + rnd.gauss(0, 0.012), aim[1] + rnd.gauss(0, 0.012)) for _ in range(300)]
    sticky = StickyHover()
    raw = [part_under(p, ring) for p in pts]
    held = [sticky.update(p, ring) for p in pts]
    changes = lambda xs: sum(a != b for a, b in zip(xs, xs[1:]))
    assert changes(held) < changes(raw) / 3
    assert held.count("blade_7") > 0.9 * len(held)
    # moving clearly to the next blade still switches
    assert sticky.update((ring[7].x, ring[7].y), ring) == "blade_8"
    # a small part on top of a big one takes over at once
    case = Target("fan_case", "Fan case", 0.5, 0.5, 0.2)
    s2 = StickyHover()
    assert s2.update((0.5, 0.62), [case, ring[0]]) == "fan_case"
    assert s2.update((ring[0].x, ring[0].y), [case, ring[0]]) == "blade_1"


def test_moving_an_existing_lock_takes_longer_than_the_first_lock():
    from canvas_app.perception.lock import DWELL_S, MOVE_FACTOR, PointLock
    from canvas_app.fusion.types import Target
    tg = [Target("blade_7", "Fan blade 7", 0.40, 0.5, 0.02), Target("blade_8", "Fan blade 8", 0.50, 0.5, 0.02)]
    lk = PointLock()
    t = 0.0
    while lk.part is None and t < 2:
        lk.update(t, (0.40, 0.5), True, tg)
        t += 0.05
    assert lk.part == "blade_7" and t <= DWELL_S + 0.1
    t0 = t
    while lk.part == "blade_7" and t < 5:
        lk.update(t, (0.50, 0.5), True, tg)
        t += 0.05
    assert lk.part == "blade_8" and t - t0 >= DWELL_S * MOVE_FACTOR - 0.05


def test_precision_cursor_moves_less_for_slow_hands_and_fully_for_fast():
    from canvas_app.perception.hands import CursorMapper
    m = CursorMapper(region=(0.0, 0.0, 1.0, 1.0))
    m.smooth = False
    m.update(0.5, 0.5, 0.0)
    x = 0.5
    for i in range(1, 11):                       # slow: 0.002 per frame at 30 fps = 0.06 / s
        x += 0.002
        out = m.update(x, 0.5, i / 30)
    assert abs((out[0] - 0.5) - 0.4 * 0.02) < 0.002          # moved ~40% as far
    out = m.update(0.9, 0.5, 11 / 30)            # a fast sweep: follows and stays near the finger
    assert abs(out[0] - 0.9) <= 0.06 + 1e-6
