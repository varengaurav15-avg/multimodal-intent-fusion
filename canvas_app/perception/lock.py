"""Point to lock: hold the pointing finger on a part briefly and it stays chosen.

Live problem (10 Dec): pointing at a part and then making a gesture (loop, peace, swipe) moves the
fingertip, so by the time the gesture fired the cursor was somewhere else and the command went to
the wrong part, or to none. With a lock, the part the user pointed at for ``dwell_s`` stays the
target of later gestures and of "this"/"that", until the user points at another part for the same
time, or points at empty space for ``release_s``. Making a gesture (hand not in the pointing
shape) never changes the lock.

Pure logic, no camera: ``update`` is called once per perception frame.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

from canvas_app.fusion.types import Target

DWELL_S = 0.6            # point this long at one part to lock it
MOVE_FACTOR = 1.7        # ... and this many times as long to move an existing lock to another part (19 Dec:
                         # aiming at fan blade 7, the lock jumped between blades 6 / 7 / 8 about 15 times)
GRACE_S = 0.2            # a short jitter off the part does not restart the dwell
RELEASE_S = 1.5          # point at empty space this long to let go


def hover_radius(t: Target) -> float:
    """How close the cursor must be to count as "on" a part. Generous for small parts (blades, bolts
    would otherwise need pixel-exact pointing), but only a small margin around big ones (fan case:
    1.8 x its radius covered most of the screen). Same rule in the UI (Scene.tsx)."""
    return max(min(1.8 * t.r, t.r + 0.03), 0.04)


def part_under(point: Optional[Tuple[float, float]], targets: Sequence[Target]) -> Optional[str]:
    """The visible part under the point. When several are (a blade in front of the fan case), the
    SMALLEST wins, then the nearest: small parts sit on top of big ones, and live the fan case kept
    taking loops meant for blade 7 (11 Dec)."""
    if point is None:
        return None
    best, best_key = None, (math.inf, math.inf)
    for t in targets:
        if not t.selectable:
            continue
        d = math.hypot(t.x - point[0], t.y - point[1])
        if d <= hover_radius(t):
            key = (round(t.r, 3), d)
            if key < best_key:
                best, best_key = t.id, key
    return best


# Sticky hover (12 Dec trace: the part under the cursor changed every 0.27 s (median) while pointing:
# 18 fan blades sit ~0.04 apart and the hand cursor wobbles ~0.035 between frames, so neighbours took
# turns and locks jumped blade 9 -> 7 -> 6). The hovered part now holds until the cursor is clearly off
# it, and a same-size neighbour must be clearly closer to take over. A smaller part on top of a bigger
# one (blade over the fan case) still takes over at once.
STICKY_KEEP = 1.6        # stay on the part until the cursor is this x its hover radius away
STICKY_SWITCH = 0.015    # a neighbour must be this much closer (screen fraction) to take over


class StickyHover:
    def __init__(self) -> None:
        self.part: Optional[str] = None

    def update(self, point: Optional[Tuple[float, float]], targets: Sequence[Target]) -> Optional[str]:
        if point is None:
            self.part = None
            return None
        new = part_under(point, targets)
        by_id = {t.id: t for t in targets if t.selectable}
        cur = by_id.get(self.part) if self.part else None
        if cur is not None and new != self.part:
            d_cur = math.hypot(cur.x - point[0], cur.y - point[1])
            if d_cur <= STICKY_KEEP * hover_radius(cur):
                tn = by_id.get(new) if new else None
                if tn is None:
                    return self.part                      # wobbled just off it: still on it
                d_new = math.hypot(tn.x - point[0], tn.y - point[1])
                smaller = round(tn.r, 3) < round(cur.r, 3)
                bigger = round(tn.r, 3) > round(cur.r, 3)
                if bigger or (not smaller and d_new > d_cur - STICKY_SWITCH):
                    return self.part                      # neighbour not clearly closer: stay
        self.part = new
        return new


class PointLock:
    def __init__(self, dwell_s: float = DWELL_S, grace_s: float = GRACE_S, release_s: float = RELEASE_S) -> None:
        self.dwell_s, self.grace_s, self.release_s = dwell_s, grace_s, release_s
        self.part: Optional[str] = None          # the locked part
        self.t_locked = 0.0
        self._cand: Optional[str] = None         # part being dwelled on
        self._cand_since = 0.0
        self._cand_seen = 0.0
        self._empty_since: Optional[float] = None
        self.hover = StickyHover()               # the part under the pointing finger, with hysteresis

    def set(self, part: str, t: float) -> bool:
        """Lock a part directly (a pinch on it). Returns True if the lock changed."""
        changed = part != self.part
        self.part, self.t_locked, self._cand, self._empty_since = part, t, None, None
        return changed

    def clear(self) -> bool:
        had = self.part is not None
        self.part, self._cand, self._empty_since = None, None, None
        return had

    def progress(self, t: float) -> Tuple[Optional[str], float]:
        """The part being dwelled on (not yet locked) and how far along, 0..1: drives the UI ring."""
        if self._cand is None or self._cand == self.part:
            return None, 0.0
        return self._cand, min(1.0, max(0.0, (t - self._cand_since) / self._need()))

    def _need(self) -> float:
        return self.dwell_s * (MOVE_FACTOR if self.part is not None else 1.0)

    def update(self, t: float, pointer: Optional[Tuple[float, float]], pointing: bool,
               targets: Sequence[Target]) -> Optional[str]:
        """Feed one frame. Returns "locked" or "released" when the lock changed, else None."""
        if pointer is None or not pointing:       # gesturing or no hand: keep everything as it is
            self._cand, self._empty_since = None, None
            return None
        pid = self.hover.update(pointer, targets)
        if pid is None:
            if self._cand is not None and t - self._cand_seen <= self.grace_s:
                return None                       # brief jitter off the part
            self._cand = None
            if self.part is None:
                return None
            if self._empty_since is None:
                self._empty_since = t
            elif t - self._empty_since >= self.release_s:
                self.part, self._empty_since = None, None
                return "released"
            return None
        self._empty_since = None
        if pid != self._cand:
            self._cand, self._cand_since = pid, t
        self._cand_seen = t
        if pid != self.part and t - self._cand_since >= self._need():
            self.part, self.t_locked = pid, t
            return "locked"
        return None
