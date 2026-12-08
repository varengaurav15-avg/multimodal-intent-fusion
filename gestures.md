# Gesture set and voice vocabulary (frozen 27 Nov 2026)

Keep this file in sync with `canvas_app/common/vocabulary.py`. Do not change after data collection starts.

## 1. Gesture classes (8 + 1)

The temporal recogniser (1D-CNN over hand landmarks) outputs 9 classes: the 8 gestures below plus `none`.
Use **either hand**, in the mirrored (selfie) view. Directions are as the user sees them: `swipe_left` is a leftward flick with either hand. Each clip is about 1 second, resampled to 32 frames.

| # | Class | Hand shape | Motion | Meaning |
|---|---|---|---|---|
| 0 | `point` | Index finger out, others curled | Steady | Aims the pointing ray, selects a target |
| 1 | `pinch_drag` | Thumb and index pinched | Pinch, then move | Move an object |
| 2 | `swipe_down` | Open hand, fingers together | Quick downward flick | Delete the targeted object |
| 3 | `peace` | Index and middle finger out | Held steady | Create an object at the pointed spot |
| 4 | `loop` | Index finger out | Draws a small circle in the air | Recolour the targeted object |
| 5 | `swipe_left` | Open hand, fingers together | Quick leftward flick | Undo |
| 6 | `fist` | Closed fist | Held about 1 s | Clear the canvas (needs spoken confirmation) |
| 7 | `wave` | Open palm, near the face | Side to side, twice | Engagement toggle: system active or idle |
| 8 | `none` | Anything else | Anything | No command (non-command class) |

Notes:
- `point` gives the target only. `wave` only toggles the system. Neither runs a command by itself.
- While the system is idle, only `wave` (with a high-confidence score and the hand near the face) is accepted.
- The `none` class gets the most data: reaching for a cup, scratching the head, adjusting hair, typing,
  talking with the hands, waving hello far from the face, and resting the hand. These are the hard negatives
  that the intent gate must reject.

## 2. Voice vocabulary (offline Vosk, restricted grammar)

| Group | Words |
|---|---|
| Commands | delete, move, color, create, undo, clear |
| Synonyms | remove (delete), make / add (create), paint (color) |
| Shapes | circle, square, triangle |
| Colours | red, green, blue, yellow, orange |
| Pointing words | this, that, it, here, there |
| Confirmation | yes, confirm, no, cancel |
| Clarification | first, second, left, right, top, bottom |
| Fillers | the, a, to, all, everything, canvas, change |

Spelling follows the American English Vosk model (`color`, not `colour`).

Example phrases:
- "delete the circle", "delete this"
- "move this there"
- "color this red", "change the circle to blue"
- "create a red square here"
- "undo"
- "clear the canvas", then "confirm"

## 3. Voice plus gesture, per command

| Command | Voice | Gesture | Target comes from |
|---|---|---|---|
| delete | "delete the circle" | `swipe_down` | Spoken shape name, or `point` |
| move | "move this there" | `pinch_drag` | `point` at the moment of "this" |
| color | "color this red" | `loop` | Spoken shape name, or `point` |
| create | "create a red square here" | `peace` | `point` at the moment of "here" |
| undo | "undo" | `swipe_left` | None |
| clear | "clear the canvas" | `fist` | None |

## 4. Confirmation rules

- `clear` always needs a spoken "confirm" or "yes".
- `delete` needs it only when triggered by a gesture alone, with no spoken word. A spoken "delete the circle" is already explicit.
- If two candidates score too closely, the system highlights them and asks the user to say "first", "second", "left", "right", "top" or "bottom", or to point more carefully.

## 5. Decisions and limits

- Both hands are tracked. Each hand has its own cursor filter. When both are visible, the dominant hand (`dominant_hand` in `config.py`, default right) drives the cursor; with one hand visible, that hand drives it.
- Every recorded clip stores which hand performed it. Record each gesture with both hands, and give the recogniser handedness as an input. Do not mirror left-hand clips into right-hand ones, because mirroring turns `swipe_left` into a rightward swipe.
- American English Vosk model. If recognition of your accent is poor, test the Indian English model later (`vosk-model-small-en-in`) and keep the same vocabulary.
- 8 classes follow the timeline. The engagement gesture is one of the 8, so a single recogniser handles both commands and the on/off toggle.
- Data targets (to be reported honestly if lower): about 25 clips per gesture per participant, and about 10 minutes of non-command movement per participant, with test participants held out entirely from training (leave-one-person-out).
