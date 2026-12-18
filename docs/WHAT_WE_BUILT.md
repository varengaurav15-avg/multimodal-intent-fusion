# What we built, and how to explain it

A walkthrough of the whole project in plain words, ordered the way you would present it.
Numbers are the latest measured ones (17 Dec 2026). The full technical record is `docs/HANDOFF.md`.

---

## 1. The one-minute pitch

A technician repairing a jet engine has dirty gloves and both hands busy. They cannot use a mouse
or a touch screen. Our system lets them work the job hands-free, with three things a person already
does naturally: **speaking, pointing / hand gestures, and looking**.

The engine is fictional (the "TF-1 demo turbofan"). The screen shows it in 3-D with a work order:
three faults to fix (a cracked fan blade, a loose bolt, a temperature probe reading hot), step-by-step
repair instructions with torque values, part cards with live (simulated) sensor readings, notes,
and a sign-off that only the verified technician can do.

**The research problem.** With three input channels, two things go wrong in real life:
1. **Did the person mean it at all?** People talk to colleagues, scratch their head, wave at someone.
   The system must not act on that.
2. **What exactly did they mean?** "Remove *this*" while pointing between two blades; speech says blade 7
   but the finger is on blade 8; a noisy room garbles a word.

So the system decides in **two stages**: first *whether* it was a command (gates), then *which* command on
*which* part (a scoring equation that weighs each input by how trustworthy it is right now). When it is
unsure, it **asks** instead of guessing, and risky actions need a "yes".

---

## 2. The equation (the heart of the project)

```
Score(command, part) = G_toggle · I_intent · [ Σ_k  w̃_k(t) · P_k(command, part)  −  λ_c · F(part) ]
                                               k = voice, gesture, gaze
```

Read it left to right:

| Piece | In plain words |
|---|---|
| **G_toggle** (0 or 1) | Is the system switched on? A wave, saying "Hey Nova", or tapping the orb switches it on. |
| **I_intent** (0 or 1) | Was this movement deliberate? A small learned model looks at how confident the gesture was, where the hand is, how fast it moves. A hand resting on the desk is not a command. |
| **P_k(command, part)** | What each input thinks: voice says "remove blade 7" with 90% confidence; the finger points at blade 7 or blade 8; gaze is around that area. |
| **w̃_k(t)** | How much to trust each input *right now*. Starts at voice 0.45, gesture 0.45, gaze 0.1 (voice and hand equal, so whichever is clearer wins; gaze lowered from 0.2 after live tests: head direction misled more than it helped), then scaled by that input's quality (a noisy word counts less) and by timing (a gesture made 3 seconds away from the word "this" counts less). |
| **λ_c · F(part)** | A penalty when the part is in a crowd of similar parts (18 fan blades next to each other). Bigger penalty for risky commands. |

Then the decision rules:
- **Too little signal** in total (everything faint or out of step): ignore and say "Sorry, say that again?"
- **Nothing says which part**: ask "Which part?"
- **Voice and pointing clearly disagree** (each ≥ 70% sure of a different part): ask which one.
- **Top two answers too close**: ask, showing both options.
- **Risk tiers**: safe commands (inspect, mark, explode view, next step, undo) need less certainty;
  high-risk ones (remove, replace, tighten, complete, reset) need a higher score and a bigger lead.
- **Can't be undone**, or "remove" from a gesture alone: ask for confirmation (say "yes" or thumbs up).
- **Sign-off and reset**: only the verified technician (Face ID + live face check).
- Otherwise: do it.

**Example to tell judges.** "Mark this" while pointing between blade 7 and blade 8. Voice is sure about
the command but says nothing about the part, so for the part it defers to the other inputs. Pointing
is split 55 / 45 between the blades. The margin is too small, so the system asks: "Fan blade 7 or fan blade 8?"
A simple rule-based system would have silently picked one.

The equation panel (top-right of the screen) shows every number of every decision live: the research
made visible.

---

## 3. The system, piece by piece

### Camera and hands
- Google MediaPipe finds 21 points on each hand, 30 times a second, for both hands.
- **Cursor** follows the index finger's knuckle, not the fingertip: curling the fingers into a gesture
  moved the fingertip about 10% of the screen and threw the aim off.
- **Active hand**: with two hands in view, the raised or pointing one drives the cursor (a recorded session
  showed the cursor following the resting hand 30% of the time before this fix).
- **Point and hold to lock**: point at a part for 0.6 s, a ring fills, and the part stays locked even if the hand
  drifts while making a gesture. Pointing at empty space for 1.5 s releases it.
- **Sticky hover**: the highlighted part does not flicker between neighbouring blades; a neighbour must be
  clearly closer to take over.
- **Pinch = tap**: pinching selects the part (or presses the button) under the cursor, like a mouse click.

### Gestures
Nine gestures (fixed list): point, pinch, swipe down, peace, loop, swipe left, fist, wave, and "none".
Mapped to commands: swipe down = remove, peace = mark, loop = inspect, swipe left = undo, fist = reset,
thumbs up / down = yes / no.

How the recogniser works: the last ~1 second of hand points goes into a small neural network
(a 1D convolutional network, under 200k parameters, 0.2 ms per run on the CPU). It fires only when one
gesture is very confident for 2 frames in a row, and it must see the hand go back to "nothing" before firing again.
Extra common-sense rules: a loop or a swipe must actually move; a fist only counts with the hand raised into
view (a relaxed hand resting at the bottom of the picture looked like a fist).

### Head direction (gaze)
A webcam cannot track eyes precisely, so we use head direction. Calibration is a moving dot the user
follows for 14 seconds (smooth pursuit). That gives far more data than clicking on 3 points, measures the
user's reaction lag, and is less boring. Then 5 check dots measure the error. Gaze is the weakest input,
so it gets the smallest weight and is never used alone to pick between conflicting parts.

### Voice
- **Speech to text:** Whisper large-v3-turbo on the graphics card, about 0.2 s for a short command. It is given a few
  sentences in the scene's vocabulary as a hint. A word list made it much worse, a natural sentence made it 0% wrong on our test clips.
- **Understanding:** two-tier. A fast keyword parser handles plain commands ("tighten bolt 4") in a few
  milliseconds. Anything else goes to a local language model (qwen3.5 4B through Ollama) that must answer in a fixed
  format with only valid commands and part names.
- **Speech benchmark (102 phrasings, including chatter, negation, questions, misheard words):**
  **99.0% correct, 0% dangerous** (a dangerous error = doing a wrong action), median 4 ms, 90% under ~1.5-1.8 s.
  Keywords alone: 74-80%. A bigger 9B model was tested: 97.1% / 1% dangerous and slower, so we kept the 4B.
- **Wake word "Hey Nova"**, like a phone assistant: room conversation is dropped before any processing.
- **Look to talk**: a short plain command works without "Hey Nova" if the person is facing the screen *and*
  their lips are moving.
- **Lip check**: speech is dropped if the person in front's lips did not move (it was someone else talking).
- **Own voice**: the microphone ignores the app's own spoken replies.
- **Common mishearings fixed**: "titan" → tighten, "bold" → bolt.

### Nova, the assistant
- Answers questions grounded in the live job: "what torque does bolt 4 need", "what should I do next", "why did you ask me that".
- Acts as an **agent with tools**: do an action, look up a part, add a note to the report, change the 3-D view
  (zoom, rotate, X-ray), set reminders and timers. "Fix the hot EGT probe" runs the repair steps one by one,
  stopping wherever the technician must say yes.
- Same safety rules as voice: risky steps need confirmation, sign-off needs the verified technician.
- Speaks up on its own: greeting, a sensor over its limit, a warning before a risky step, a tip when someone
  is struggling (e.g. forgetting "Hey Nova" twice).
- **Brain chain**: Claude (if a key is set) → free cloud models (Google Gemini, then Groq) → the local model.
  If one fails or hits its free limit, the next takes over instantly; when one model runs out of its daily
  allowance it switches to another model on the same service. Only the question and fictional job data are
  sent; never audio, video, faces or names. With no internet it still answers from local data.
- **Knows the outside world**: live weather (Open-Meteo), today's news (Google News), and web search
  (optional free Tavily key; without it, web questions are answered from news headlines). "Hey Nova, will it
  rain in London tomorrow?" takes about 4 seconds.
- **Remembers people**: "remember I'm based in Bengaluru" is kept across days for signed-in users, and used
  ("what's the weather" then means Bengaluru). A guest's memories last only their visit. It forgets on request.

### Face ID and security
- Sign-up: 4 photos at each of 5 head poses, quality-checked. Recognition with ArcFace (a face-matching
  network) on the laptop. Face data never leaves the laptop.
- **Liveness**: blink and turn your head in a random order, so a still photo fails.
- Sign-off and reset need: recognised at full strength in the last 3 s + liveness passed this session.
- Guests can do everything except those two actions. Judges use guest mode with one tap.

### The screen
- React + three.js in the browser, "glass" style (translucent panels, soft motion), dark industrial theme,
  original icons and fonts (no Apple assets).
- 3-D engine with 53 parts, each selectable: exploded view, X-ray, colour by status.
- Work order and manual on the left, part card + equation panel + camera on the right, Nova's orb and live
  captions at the bottom, confirm / "which one?" sheets, a gesture guide, AR callouts on parts.
- Pre-flight status of every component: the app never shows an error, it degrades and says what is off.

### It learns from use, every day
- **Misheard words**: if a command fails and the person repeats it, the system compares the two and learns
  the swap ("tieton" → tighten) after it has seen it 3 times (5 for risky commands; never for sign-off or reset).
- **Gestures**: every gesture that led to an action nobody undid becomes a new training example; one that was
  undone or refused becomes a "this was not a gesture" example. Hand points only, never video.
- **Trust between inputs**: every decision with a known right answer (a chosen option, a yes, no undo) is kept
  to tune how much voice, pointing and gaze are trusted.
- **Every night at 3 am** (plugged in, app closed) it retrains on what it collected, tests the new gesture
  model on the same strangers, and switches only if recall, precision and ignored are all at least as good.
  Otherwise the old model stays. This is the key point for judges: **it can only get better, never worse,
  because every change has to pass the same test on people it never saw.**

### Data and logs
- SQLite database on the laptop (people, face embeddings, every event, trial results).
- Every decision is logged with the full equation breakdown, so all baselines can be re-computed offline.
- The work order survives a restart.

---

## 4. Gestures for strangers: the hardest part

**The problem.** Judges are strangers. A model trained on 3 people (Gaurav + two from Pavan's recordings,
~1,270 takes) learns *their* style. Tested on people it had never seen, the first model caught only about
**36%** of gestures.

**What we did:**
1. **Public datasets of thousands of other people**, each used for the gestures it shares with ours:
   - **Jester** (20BN, 148k short videos): swipes, waving, no-gesture.
   - **HaGRIDv2** (~22,000 people's hand photos): pointing, peace, fist, and many "other hand shapes" as
     things that must NOT fire. Photos have no motion, so we gave each one the motion of a real recording.
   - **IPN Hand** (50 people at their own webcams): pointing, swipes, non-gestures.
2. **Augmentation**: varied finger lengths, hand tilt, drifting held poses. Never mirrored, because swipe left
   would become swipe right.
3. **Ensemble**: 6 copies of the model trained with different random starts, averaged. With so few people, luck
   of the random start changed scores as much as any recipe change; averaging removes that.
4. **The fist rule** (hand must be raised): most false alarms were resting hands at the bottom of the picture.
5. **Honest testing**: thresholds are chosen on one half of the unseen people and the score is reported once on the
   *other* half. No peeking.

**Result on people the model never saw:**

| | Recall (gestures caught) | Precision (right one when it fires) | Ignored (normal movement not firing) |
|---|---|---|---|
| First model | ~36% | - | - |
| **Live model (17 Dec)** | **85.4%** | **96.3%** | **87.9%** |

Per gesture: fist 95%, wave 91%, point 82%, swipe down 81%, swipe left 79%.

Things we tried that did not help (worth saying, it shows rigour): mixing other network types (GRU, Transformer,
graph network) into the average scored the same recall but more false fires (ignored 82-83%); a "fist must be
still" rule (movement overlapped too much).

**Why it is still fine for the demo:** a gesture that is missed just does nothing; a wrong one is rare (96% precision),
and risky actions from a gesture alone still ask for confirmation. Voice, point-and-hold and pinch are the
dependable path; gestures are shortcuts.

---

## 5. Numbers you can quote

| What | Number |
|---|---|
| Camera / tracking speed | 30 frames/s (laptop plugged in) |
| Gesture model run time | 0.2 ms on CPU |
| Gestures on unseen people | 85.4% recall, 96.3% precision, 87.9% ignored |
| Speech understanding | 99.0% correct, 0% dangerous, median 4 ms |
| Speech to text (short command) | ~0.2 s on the GPU |
| Nova first spoken sentence | ~0.5-0.9 s (local); ~0.4 s to first word on the free cloud model |
| Typed / plain spoken command to action | ~0.3 s |
| Intent gate on held-out people | 0-1.1% false activations, 97-99.5% of deliberate gestures kept |
| Parts in the 3-D engine | 53 |
| Automated tests (after self-learning) | 308, all passing |

---

## 6. Bugs we found and fixed (good stories to tell)

- **"Thank you" confirmed a removal.** Faint room noise was transcribed as "Thank you" and taken as "yes" to
  "remove EGT probe 2". Fix: only real yes-words count, the answer must come after the question, and very
  quiet filler words are dropped.
- **Chatter became a command.** A side conversation was read by the language model as "remove EGT probe 2".
  Fix: long sentences with no command word and no engine word are treated as conversation.
- **The wave switched the system off 40 times in 5 minutes** from normal movement. Fix: a wave only switches on.
- **"Loop" fired on a still pointing finger.** Fix: motion gestures must actually move (checked on all 1,265 recordings).
- **Face ID flickered** between the technician and guest. Fix: keep the signed-in person unless clearly someone else,
  but still demand full-strength recognition for sign-off.
- **The camera ran at 16 fps** with the default Windows driver; switching driver gave 30.
- **Whisper hallucinated** "you", "uh" from silence. Fix: confidence filters.

---

## 7. Honest limits (say these before someone else does)

- **Gestures on strangers are ~85%, not product-grade.** Only 3 recorded people; public datasets cover 4 of our 9
  gestures, so loop, pinch and peace are tested only on our own people.
- **Liveness without a depth camera**: a replayed video of the technician could pass.
- **Gaze from head direction**, not eyes: rough, so it has the lowest weight.
- **Local language model is small (4B)**: good for commands and short questions, not expert knowledge; the cloud
  models are better but need internet and have free daily limits.
- **Conflict trials** (the comparison against rule-based baselines with real participants) are still to run;
  the scripts are ready.

---

## 8. Likely questions

**Why not just use voice?** Voice fails in noise and for "this one" without pointing. Pointing fails between tightly
packed parts. Each covers the other's weak spot; the equation decides how much to trust each, moment by moment.

**What is new compared to existing systems?** Two stages (intent first, then target), trust weights that change with
input quality and timing, a crowding penalty, risk tiers, and asking instead of guessing when inputs conflict.

**How do you know it works for people it hasn't seen?** Every learned part is tested on people left out of training;
gestures on public datasets' people, with thresholds tuned on one half and scored on the other.

**What happens if the internet goes down?** Nova falls back to the local model; everything else runs on the laptop anyway.

**Is anyone's data stored?** Hand recordings are stored as points, not video. Face data stays on the laptop.
Nothing personal goes to the cloud.

**Why a fictional engine?** No real manufacturer's data or branding; the procedures are realistic but invented.

**Does it really learn?** Yes, in four ways (words, gestures, trust weights, Nova's memory). A new gesture model
only goes live if it scores at least as well on people it never saw. The learning is on by default and can be
switched off (`--no-learning`).

**Who did what?** Pavan built the foundation (Phase 0-2: environment, perception and the 2-D canvas demo) and recorded
two participants. Varun designed the scoring equation and the system, and led the rest of the build.
