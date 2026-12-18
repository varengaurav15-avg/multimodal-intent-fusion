# Conflict trials: step-by-step (for Objective 3)

These trials produce the numbers the report still needs: command accuracy, wrong-target rate and
response latency of the proposed fusion against the rule-based baselines (fixed weights,
speech-over-gesture, no conflict check, no friction). Every baseline is re-scored offline from the
same trials, so each person only does the session once.

**You need:** at least 3 people (5-6 is better), about 25 minutes each (trials 15-20 min, Part B 5 min). Different people from the
ones who recorded gestures are best; the same people are fine too.

## Before the first person

1. Laptop **plugged in**, other apps closed (Chrome, Cursor, VPN): the camera must run at 30 fps.
2. Good light on the face. Speakers at about half volume (the "loud" block plays noise through them).
3. Double-click `run_server.bat`. Wait until the page opens and the pre-flight list is green.

## For each person

1. **Participant id.** Give each person the next id: P02, P03, P04 ... (P01 was a test run). Write
   down which id is which person (on paper, not in the repo).
2. **Gaze calibration** (about 30 s). Start screen -> **Calibrate gaze**. The person follows the
   moving dot with their eyes, keeping their head natural, then looks at 5 dots. If the result says
   "poor", press Retry once. Without this step the "look at it" trials are skipped.
3. **Start the trials.** Start screen -> **Test mode**. Type the participant id, keep Reps at 3, press
   **Start session**. It runs on its own: about 90 short trials, about 15 minutes. One half is quiet,
   the other half plays noise from the speakers (which comes first is random).
4. **What to tell the person** (read this out before starting):
   > "Circles appear on the screen and one is green. Read the line at the bottom and do exactly
   > that, about the green circle. No need to say Hey Nova here. Sometimes it asks you to point at
   > one circle but say a different number: that's on purpose. Speak normally, don't rush.
   > Some rounds play noise; just carry on."

   The five kinds of round they will see:

   | On screen | What they do |
   |---|---|
   | Say: "mark target 4" | just say it |
   | Point at the green target and say "mark this" | point with one finger, then speak |
   | Point at the green target, then show a peace sign | point, then make the peace sign |
   | Keep your hands down. Look at the green target and say "mark this" | eyes only, then speak |
   | Point at the green target but say "mark target 7" | point at green, say the other number |

5. Each round flashes its result (correct / clarified / wrong / missed). **Don't help or correct
   them during the session**: the honest result is what we measure.
6. When "Session finished" appears, press the X (top right) to go back to the start screen. Next person.

If something goes wrong mid-session (someone walks off, the camera freezes): press **Stop**, then start
again with the same id. Both runs are kept and the evaluation uses all of them.

## Part B: 5 minutes of "doing nothing" (false activations, Objective 1)

This measures how often the system acts when nobody meant it, with no intent gate vs the rule gate
vs the learned gate. It needs its own server run, so nothing else is mixed in.

1. Close the server window. Double-click `run_server.bat` again. Write down the time.
2. On the start screen press **Continue as guest**. Leave the system switched on.
3. The person sits in front of the laptop for **5 minutes** and does ordinary things **without giving
   any command**: talks with their hands, reaches for a bottle, scratches their head, types on a
   phone, chats with you, points at things while explaining. Don't say "Hey Nova".
4. Close the server window. Next person: same again (one server run each).

Tell me the times; each run is one session in the log, and I evaluate them with
`false_activations --session <id> --minutes 5`.

## After the last person

Tell me (Claude) "trials done". I will run:

```
.venv\Scripts\python -m canvas_app.learning.train_weights      # learned weights, kept only if better on new people
.venv\Scripts\python -m canvas_app.evaluation.trials_eval      # proposed vs baselines -> results/trials (tables + charts)
.venv\Scripts\python -m canvas_app.evaluation.false_activations
```

and put the results into `docs/final_report_updates.md`.

Privacy: the trials store only the decisions and the hand/gaze numbers, no video and no audio.
