"""Single source of truth for the gesture set and the voice vocabulary.

FROZEN on 27 Nov 2026. Do not change after data collection starts, because the
recorded clips and the trained models depend on these exact names and order.
Keep gestures.md (project root) in sync with this file.
"""

# ---------------------------------------------------------------- gestures
# Eight gesture classes for the temporal recogniser, plus one non-command class.
GESTURE_CLASSES = [
    "point",        # index finger out: aims the pointing ray (selects a target)
    "pinch_drag",   # thumb-index pinch held and moved: move an object
    "swipe_down",   # quick downward flick of the open hand: delete
    "peace",        # index + middle finger out, held: create at the pointed spot
    "loop",         # index finger draws a small circle in the air: recolour
    "swipe_left",   # quick leftward flick of the open hand: undo
    "fist",         # closed fist held for about 1 s: clear the canvas
    "wave",         # open palm waved side to side twice near the face: engage on/off
]
NON_COMMAND = "none"  # everything else the hands do (reaching, scratching, talking...)

ALL_CLASSES = GESTURE_CLASSES + [NON_COMMAND]  # 9 outputs for the network
CLASS_TO_INDEX = {name: i for i, name in enumerate(ALL_CLASSES)}
INDEX_TO_CLASS = {i: name for name, i in CLASS_TO_INDEX.items()}

# Input format for the 1D-CNN
NUM_LANDMARKS = 21     # MediaPipe Hands landmarks
SEQUENCE_FRAMES = 32   # each clip is resampled to 32 frames (about 1 second)
HANDS = ("left", "right")  # gestures are accepted from either hand; clips record which hand was used

# Which gesture drives which command (the voice word is the other half)
GESTURE_TO_COMMAND = {
    "pinch_drag": "move",
    "swipe_down": "delete",
    "peace": "create",
    "loop": "color",
    "swipe_left": "undo",
    "fist": "clear",
}
# "point" only supplies the target; "wave" only toggles the system on and off.

# ------------------------------------------------------------------- voice
COMMAND_WORDS = ["delete", "move", "color", "create", "undo", "clear"]
SYNONYMS = {"remove": "delete", "make": "create", "add": "create", "paint": "color"}
SHAPE_WORDS = ["circle", "square", "triangle"]
COLOR_WORDS = ["red", "green", "blue", "yellow", "orange"]
DEICTIC_WORDS = ["this", "that", "it", "here", "there"]
CONFIRM_WORDS = ["yes", "confirm", "no", "cancel"]
CLARIFY_WORDS = ["first", "second", "left", "right", "top", "bottom"]
FILLER_WORDS = ["the", "a", "to", "all", "everything", "canvas", "change"]

# Commands that always need a spoken "confirm" (or "yes") before they run.
# "delete" also needs it when it is triggered by a gesture alone (no spoken word).
ALWAYS_CONFIRM = ["clear"]

# Word list given to the Vosk recogniser as a restricted grammar.
VOSK_GRAMMAR = sorted(
    set(
        COMMAND_WORDS
        + list(SYNONYMS.keys())
        + SHAPE_WORDS
        + COLOR_WORDS
        + DEICTIC_WORDS
        + CONFIRM_WORDS
        + CLARIFY_WORDS
        + FILLER_WORDS
    )
) + ["[unk]"]
