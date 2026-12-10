# Backend guide

## Run it

| What | How |
|---|---|
| Start the system | `run_server.bat` (opens http://127.0.0.1:8765). Options: `--no-llm`, `--no-speech`, `--whisper-model distil-large-v3` |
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
         ─► Stage 1: G_toggle (wave) × I_intent (gate) ─► Stage 2: Σ w_k P_k − λF, margin,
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
  a tap on the orb: stop speaking, play a chime, show "Listening"; the toggle is switched on too), `new_face` (unknown face in view 3 s:
  offer the one-minute setup, once per face), `gestures_personalised`, `face_adapted` (Face ID took a
  new sample of the signed-in user); `take` carries `feedback`
  {recognized, match, message} for instant tutorial feedback
- `assistant` events (the voice assistant, default name "Nova"; `canvas_app/assistant/`):
  `{id, kind: "answer" | "proactive", state: "thinking" | "partial" | "done", text, sentence, question?,
  source?, topic?, priority?, suggestion?}`. **Speak every non-empty `sentence` as it arrives** (answers are
  streamed sentence by sentence, first one after ~0.5-0.9 s); `text` is the whole answer so far. Wrap
  speech in `speaking` on/off. Proactive messages come with `topic` (welcome / safety / progress / focus /
  idle / mute), `priority` (2 = safety: show prominently) and sometimes a `suggestion` {command, target,
  target_name}: it is followed by a `pending` with kind `"suggest"` (Yes / No sheet; "yes", thumbs up or
  `resolve confirm` runs it through the normal rules; any other command or gesture drops it,
  state `"dropped"`). `state.assistant` = {name, answering, proactive}.
  `state.speech` = {listening (user talking now), processing (speech ended, being understood: show
  "thinking"), awake ("Hey Nova" heard, waiting for the request, 8 s), level, snr_db, ready}.
- client → `{"type":"targets","items":[{"id":"blade_7","x":0.41,"y":0.52,"r":0.02,"visible":true}]}`
  about 15 times a second: where each part is on screen (projected from 3-D). `visible: false` (off screen or
  hidden behind another part) only stops pointing and gaze from picking it; it can still be named. **Required**: the
  pointer and gaze are matched against these positions.
- client → `resolve` (`confirm` / `cancel` / `choose` + index), `command` (touch fallback), `wake` (tap on the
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
2. Command needs a part and nothing indicates one → ask "which part?".
3. Speech and pointing each clearly (p ≥ 0.7) pick different parts → ask which one.
4. Top two within the margin and together convincing → ask (two options).
5. Best score below 0.2 → ignore.
6. Sign-off / reset without the verified technician → refused, with the reason shown.
7. Cannot be undone, or "remove" from a gesture alone → confirm (voice "yes" or thumbs up).
8. Otherwise → execute.

An input with no opinion on the command or the part defers to the others (weighted consensus),
so "mark *this*" plus pointing is not penalised for naming no part.
