# Backend guide

## Run it

| What | How |
|---|---|
| Start the system | `run_server.bat` (opens http://127.0.0.1:8765). Options: `--no-llm`, `--no-speech`, `--whisper-model distil-large-v3`, `--always-listening` (act on all speech, not only after "Hey Nova" or a short order said facing the screen), `--fresh-job` (new work order instead of resuming `data/workorder.json`), `--no-cloud` (Nova on the local model only) |
| Let Nova use Claude in the cloud | `tools\set_claude_key.bat` (paste an Anthropic API key once; without it, or offline, Nova uses the local model) |
| Give Nova a big free model in the cloud | `tools\set_free_key.bat` (free Groq and/or Google Gemini key, no card; run it once per service; order: Claude if set, Gemini, Groq, then the local model) |
| Give Nova full web search + a home city for the weather | `tools\set_search_key.bat` (free Tavily key, optional; without it Nova still has live weather and news, and answers web questions from news headlines) |
| Self-learning every night | `tools\install_nightly.bat` once (Windows runs `tools\nightly_learn.bat` at 3 am when plugged in; result in `tools\nightly_learn_log.txt`; new gesture model only if better on unseen people). `tools\uninstall_nightly.bat` stops it; `run_server.bat --no-learning` collects nothing |
| Run all tests | `run_tests.bat` (results in `test_log.txt`) |
| Pre-train on public data (no volunteers needed) | `tools\pretrain.bat` (HaGRID shapes, then Jester motion; GPU) |
| Train after recording sessions | `tools\train_all.bat` (ablation table scored by live replay, best recipe picked + trained automatically, intent gate) |
| One-minute personal setup (signed-in user) | `tools\quick_setup.bat` |
| Train the weight network after trials | `.venv\Scripts\python -m canvas_app.learning.train_weights` |

If something fails, the reason is in the matching `*_log.txt`.

Stored data: `data/app.db` (SQLite: people, Face ID data, every event, trial results; see
`canvas_app/core/db.py`) plus files for gesture clips, models and per-person calibration.
`logs/session_*.jsonl` is a plain-text backup of the events.

## What runs where

```
camera ─► HandTracker (2 hands) ─┐
       ─► FaceTracker (pose, blendshapes) ─► gaze (pursuit-calibrated) ─┐
       ─► GestureRecognizer (trained ONNX) + MediaPipe canned gestures ─┤
       ─► Face ID (ArcFace, own thread) ─► user / guest / liveness      │
mic ─► VAD ─► Whisper (GPU) ∥ Vosk ─► keyword parser + local LLM ───────┤
                                                                        ▼
         episode (speech + gesture, deictic word time) ─► evidence P_k(cmd) × P_k(part)
         ─► Stage 1: G_toggle (wave on) × I_intent (gate) ─► Stage 2: Σ w_k P_k − λF, margin,
            conflict check ─► execute / confirm / clarify / ignore ─► work order ─► UI
```

Main files: `server/runtime.py` (the loop), `server/app.py` (API), `fusion/engine.py` (the equation),
`maintenance/scenario.py` (TF-1 parts, faults, procedures: fictional demo data),
`speech/` (Whisper, Vosk, LLM), `security/face_id.py`, `trials/runner.py`.

## Front-end contract

WebSocket `/ws`:
- server → `{"type":"hello", catalog, preflight, workorder, profiles, recent, state}` once
- server → `{"type":"state", state}` about 20 times a second (hands, face, gaze, gates, user, speech, pending...)
- server → `{"type":"event", event}` for: `decision` (full equation breakdown), `action`, `pending`,
  `transcript`, `asr`, `assistant`, `toast`, `user`, `enroll`, `liveness`, `calibration`, `take`,
  `trial`, `trials`, `toggle`, `workorder`, `preflight`, `gesture`, `partial` (live words while the user is
  still speaking, ~10x/s, rough; replaced by the `transcript`; not written to the log), `wake` ("Hey Nova" or
  a tap on the orb: stop speaking, play a chime, show "Listening"; the toggle is switched on too), `lock` ({part, name}: a part was
  locked by pointing at it 0.6 s, or released with part null; `state.lock` = {part, dwell, progress} drives the cursor ring), `tap` ({hand, x, y, part, name}: a pinch; the UI presses the
  `data-hand-tap` button under x,y or selects the part), `grab` ({on}: two open hands held still grabbed / let go of the 3-D view; `state.grab` = {active, arming 0..1}),
  `view_move` ({zoom, rotate, tilt}: small view steps ~15 a second while the view is held; not logged), `new_face` (unknown face in view 3 s:
  offer the one-minute setup, once per face), `view` ({xray?, home?, zoom? (+1 closer / -1), rotate?
  (degrees)}: Nova changed the 3-D view), `gestures_personalised`, `face_adapted` (Face ID took a
  new sample of the signed-in user); `take` carries `feedback`
  {recognized, match, message} for instant tutorial feedback
- `assistant` events (the voice assistant, default name "Nova"; `canvas_app/assistant/`; an agent with tools):
  `{id, kind: "answer" | "proactive", state: "thinking" | "partial" | "acting" | "done", text, sentence, question?,
  tool?, args? (acting: what it is doing), actions? (done: what it did),
  source?, topic?, priority?, suggestion?}`. **Speak every non-empty `sentence` as it arrives** (answers are
  streamed sentence by sentence, first one after ~0.5-0.9 s); `text` is the whole answer so far. Wrap
  speech in `speaking` on/off. Proactive messages come with `topic` (welcome / safety / progress / focus /
  idle / mute / coach (a tip for a struggling user) / agent (an agent job carried on after a "yes") / reminder (a
  reminder or timer the user set is due; `reminder` events {state: set | due, text} too) / question (an open
  confirm / clarify question said aloud in a few words; the `pending` sheet carries the details)), `priority` (2 = safety: show prominently) and sometimes a `suggestion` {command, target,
  target_name}: it is followed by a `pending` with kind `"suggest"` (Yes / No sheet; "yes", thumbs up or
  `resolve confirm` runs it through the normal rules; any other command or gesture drops it,
  state `"dropped"`). `state.assistant` = {name, answering, proactive}.
  `state.speech` = {listening (user talking now), processing (speech ended, being understood: show
  "thinking"), awake ("Hey Nova" heard, waiting for the request, 8 s), wake_word (wake-word mode on:
  listening/processing are only true for speech that will be acted on), level, snr_db, ready}.
  `state.lock.hover` = the part under the pointing finger (sticky; highlight it).
- client → `{"type":"targets","items":[{"id":"blade_7","x":0.41,"y":0.52,"r":0.02,"visible":true}]}`
  about 15 times a second: where each part is on screen (projected from 3-D). `visible: false` (off screen or
  hidden behind another part) only stops pointing and gaze from picking it; it can still be named. **Required**: the
  pointer and gaze are matched against these positions.
- client → `resolve` (`confirm` / `cancel` / `choose` + index), `command` (touch fallback; optional `how: "pinch"` when a hand pinch made it), `wake` (tap on the
  assistant orb = "Hey Nova"),
  `toggle`, `text` (typed command, same understanding as speech), `speaking` (`{"on": true|false}`
  around any text-to-speech, so the microphone ignores the app's own voice), `proactive`
  (`{"on": bool}`: may the assistant speak up on its own; safety alerts always stay on)

REST: `GET /api/catalog | preflight | state | workorder | report | report.html | profiles | record/info | trials/status
| setup/plan?hand=right`,
`POST /api/faceid/enroll {name, role} | faceid/cancel | faceid/verify | user/guest | calibrate/start |
record/start {label, hand} | record/cancel | record/delete_last | gestures/enroll | mode {mode} |
notes {text, part} | workorder/reset | trials/start {config} | trials/stop`, `DELETE /api/profiles/{id}`.
Video: `GET /video.mjpg`.

Gaze calibration: after `POST /api/calibrate/start` the UI draws the dot with the same path as
`perception/gaze.py: pursuit_dot(t)` (starting 1 s later, 14 s long), then the 5 check dots
(1.6 s each). The backend measures the user's lag itself, so the UI does not need to be in perfect sync.

## Decision rules (Stage 2)

1. System off or movement judged unintentional → ignore.
2. No command from any input → ignore.
2b. Too little signal in total (Σ_k u_k < 0.225: inputs faint, unsure or out of step in time) → ignore,
   ask to repeat (toast "Say it again?").
3. Command needs a part and nothing indicates one → ask "which part?".
4. Speech and pointing each clearly (p ≥ 0.7) pick different parts → ask which one (gaze excluded). In the demo
   scene only for HIGH-tier commands; for SAFE ones the equation's winner is taken (reason "inputs disagreed: the
   equation chose", `extra.conflict_resolved`). The test canvas asks for every tier.
5. Top two within Margin_c and together ≥ Min_c → ask (two options).
6. Best score below Min_c → ignore.
7. Sign-off / reset without the verified technician → refused, with the reason shown.
8. Cannot be undone, or "remove" from a gesture alone → confirm (voice "yes" or thumbs up).
9. Otherwise → execute.

Min_c / Margin_c / λ_c come from the command's risk tier: SAFE (inspect, mark, explode, assemble,
next/previous step, undo) 0.18 / 0.08 / 0.06; HIGH (remove, replace, tighten, complete, reset)
0.32 / 0.15 / 0.12. The `decision` event's `extra` carries `u`, `signal`, `signal_min`,
`time_factor`, `tier`, `min_score`, `required_margin`; `info.evidence.<k>.dt` = input time − t_ref.

An input with no opinion on the command or the part defers to the others (weighted consensus),
so "mark *this*" plus pointing is not penalised for naming no part.
