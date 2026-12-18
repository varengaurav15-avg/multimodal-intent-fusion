"""The cursor follows the hand in use, not a fixed dominant hand (12 Dec trace)."""
import numpy as np

from canvas_app.common.packet import HandState
from canvas_app.perception.hands import HandTracker


def hand(label, wrist_y, pointing=False):
    lm = np.zeros((21, 3), np.float32)
    lm[:, 1] = wrist_y
    lm[0] = (0.5, wrist_y, 0)
    # fingers: index straight up; others curled (tips closer to the wrist than their middle joints)
    for i, (tip, pip) in enumerate(((8, 6), (12, 10), (16, 14), (20, 18))):
        lm[pip] = (0.5 + 0.01 * i, wrist_y - 0.10, 0)
        lm[tip] = (0.5 + 0.01 * i, wrist_y - (0.20 if (i == 0 and pointing) else 0.05), 0)
    return HandState(landmarks=lm, handedness=label, score=0.9, ray=None, cursor=(0.5, 0.5))


def tracker():
    tr = HandTracker.__new__(HandTracker)          # no MediaPipe model needed for the ordering rule
    tr.dominant, tr._active, tr._switch_since = "right", None, None
    return tr


def test_raised_hand_gets_the_cursor_not_the_resting_one():
    tr = tracker()
    out = tr.order_active([hand("Right", 0.75), hand("Left", 0.55, pointing=True)], 0.0)
    assert out[0].handedness == "Left"


def test_switch_needs_a_clear_and_lasting_difference():
    tr = tracker()
    tr.order_active([hand("Left", 0.55)], 0.0)                         # left hand in use
    for k in range(5):                                                  # right hand raised briefly
        out = tr.order_active([hand("Left", 0.55), hand("Right", 0.40)], 0.033 * (k + 1))
    assert out[0].handedness == "Left"                                  # < 0.25 s: no switch
    for k in range(10):
        out = tr.order_active([hand("Left", 0.55), hand("Right", 0.40)], 0.2 + 0.033 * k)
    assert out[0].handedness == "Right"                                 # held: switches
    for k in range(20):                                                 # similar heights: stays put
        out = tr.order_active([hand("Left", 0.42), hand("Right", 0.40)], 1.0 + 0.033 * k)
    assert out[0].handedness == "Right"


def test_tie_goes_to_the_dominant_hand():
    tr = tracker()
    assert tr.order_active([hand("Left", 0.5), hand("Right", 0.5)], 0.0)[0].handedness == "Right"
