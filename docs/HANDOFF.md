# Handoff: complete project record (as of 9 Dec 2026, 11:00 IST)

Written at the move from the Claude app to Claude Code in Cursor. Everything earlier sessions
knew is here. If something in the code contradicts this file, trust the code and update this file.

---

## 1. The project in one page

**Course:** BCI586 mini project (Varun + teammate Pavan). **Demo and judging: 12 Dec 2026.**
Judges are strangers and WILL try it themselves, so it must work for people it never saw.

**Research question:** when a user gives commands with voice, hand gestures and head direction,
decide (Stage 1) *whether* they meant a command at all, and (Stage 2) *which* command and *which*
object, even when inputs are noisy or contradict each other.

```
Score(c,p) = G_toggle · I_intent · [ Σ_k w̃_k(t) · P_k(c,p)  −  λ_c · F(p) ]    k ∈ {voice, gesture, gaze}
P_k(c,p)   = P_k(c) × P_k(p | c)                         (c, p) = (command, part) candidate
u_k        = w_k · r_k · exp(−(t_ref − t_k)² / 2σ_t²),  σ_t = 0.8 s,  input dropped if r_k < 0.05
w̃_k        = u_k / Σ_m u_m;   signal gate: Σ_k u_k ≥ 0.225, else ignore ("say that again")
```
(New equation from Varun, 10 Dec evening: per-command risk tiers + time-weighted inputs + signal gate.)
- **G_toggle** ∈ {0,1}: engagement switch, switched ON by a wave (open palm side to side near the face; a wave
  never switches it off since 11 Dec, off = the UI switch);
  calling the assistant ("Hey Nova") or tapping its orb also switches it on.
- **I_intent** ∈ {0,1}: intent gate: deliberate vs incidental movement (rules now; learned model optional).
- **w̃_k(t)**: per-input trust = base weight (voice .45, gesture .45, gaze .1 since 19 Dec; was .5 / .3 / .2; signal gate 0.225, was 0.25) × reliability r_k × time
  factor, renormalised. t_ref = the deictic word's time, else the gesture's, else speech start; t_k = the
  point of input k's evidence span (utterance words / gesture frames) closest to t_ref (pointer and gaze
  are read at t_ref). Typed input has no word times: no time weighting. Optional learned weight network
  replaces w̃ only if it wins on held-out people; the signal gate stays.
- **F(p)** = 1 − exp(−Σ_j exp(−d²/2s²)), s = 2.5·max(r): crowding friction.
- **Risk tiers** (`fusion/engine.py: EngineConfig.tiers`): SAFE {inspect, mark, explode, assemble,
  next_step, previous_step, undo}: λ_c 0.06, Min_c 0.18, Margin_c 0.08. HIGH {remove, replace, tighten,
  complete, reset}: λ_c 0.12, Min_c 0.32, Margin_c 0.15. Min/Margin use the best candidate's tier.
  Commands without a tier (generic test sets) keep λ 0.10, Min 0.20, Margin 0.10.

**Demo scene:** a hands-free industrial AR maintenance assistant on a FICTIONAL "TF-1 demo
turbofan" (no real manufacturer names/branding anywhere). Work order with 3 faults (cracked fan
blade 7, loose fan-case bolt 4, EGT probe 2 reading hot), guided repair steps with torque specs,
part cards with live (simulated) sensor readings, exploded / X-ray views, voice notes, sign-off
gated by Face ID + liveness, audit trail, printable report.

**Test mode:** separate test canvas (grid of circles) for all measurements, where spacing and
noise are controlled. The demo scene is not used for evaluation.

**Synopsis evaluation metrics:** false activations per minute, wrong-target rate, command success
rate, end-to-end latency. Baselines: rule-based gating; fixed speech-over-gesture rule; fixed-weight
fusion. All learned parts are tested leave-one-person-out (people never seen in training).

---

## 2. Hard rules (never break)

1. **Work only in this copy** (`Desktop\canvas-project-varun`). Never modify, push to, or open PRs
   against Pavan's original repo. Remote `pavan` = Pavankumar202/live-interactive-motion-vision: read only.
   Remote `origin` = varengaurav15-avg/multimodal-intent-fusion (PUBLIC).
2. **The repo is public.** Never commit `data/`, `models/`, logs, face embeddings, recordings,
   `.env`, tokens, or InsightFace weights (non-commercial licence: must not be redistributed).
   Check `git status` and the diff before every push. Commit/push only when Varun asks.
3. **Face data stays on the laptop.** Recordings are stored as landmarks (not video).
4. **No real brands**: no real engine makers, no Apple logos/icons/fonts (the UI is "iOS-like",
   not Apple's assets). Use Inter/Geist-style fonts and original icons.
5. **The demo must not show errors.** Every component degrades gracefully (preflight shows status;
   UI never shows a stack trace). Prefer reliability over novelty when they conflict near the demo.
6. **Gesture class names/order are FROZEN** (`canvas_app/common/vocabulary.py`): recorded clips and
   trained models depend on them.
7. **Never mirror clips during augmentation** (direction-dependent gestures like swipe_left).
8. `.bat` files must have **CRLF** line endings. Every script logs to a `*_log.txt` next to it.
9. Don't run two CPU-heavy jobs at once (e.g. Jester extraction + pytest made a test take 17 min).

---

## 3. Machine and environment (the demo laptop)

- Windows 11, MSI laptop. **RTX 4070 Laptop 8 GB** (driver 595.79, CUDA 13.2), **i9-14900HX** (32 threads),
  30 GB RAM, ~1.2 TB free. Project: `C:\Users\varen\Desktop\canvas-project-varun`.
- Python 3.12 venv at `.venv` → always use `.venv\Scripts\python`.
- Key versions: MediaPipe 1.3.0 (Tasks API only; `mp.solutions` no longer exists), NumPy 2.5.5,
  OpenCV 5.1.0.95, **torch 2.15.0+cu132 (CUDA verified)**, onnx 1.23.2, onnxruntime 1.32.0 (CPU),
  faster-whisper 1.2.1 + ctranslate2 4.9.2 (CUDA 12 cuBLAS/cuDNN 9 via pip `nvidia-*-cu12` wheels;
  `speech/asr.py: add_cuda_dll_dirs()` adds their DLL folders on Windows; "ctranslate2 cuda devices 1"
  was confirmed), fastapi 0.165.2, uvicorn 0.56.0, ollama (py) 0.6.5, vosk 0.3.45, sounddevice 0.5.6, pytest 9.2.0.
- **Ollama** 0.40.21 with `qwen3.5:4b` (primary), `qwen3:4b` (backup), `llama3.2:3b`. Ollama must be running.
- Node v24.14.1 (for the front end). Git 2.54, GitHub CLI logged in as `varengaurav15-avg`.
- `requirements.txt` is pinned; `wheelhouse/` holds verified wheels for offline reinstall.

### What is downloaded (all done, verified)
| Path | What |
|---|---|
| `models/hand_landmarker.task`, `face_landmarker.task`, `gesture_recognizer.task` | MediaPipe models |
| `models/whisper/large-v3-turbo`, `models/whisper/distil-large-v3` | Whisper (CTranslate2) |
| `models/face/w600k_r50.onnx` (+ rest of buffalo_l) | ArcFace (InsightFace, non-commercial) |
| `models/vosk-model-small-en-in-0.4`, `models/vosk-model-small-en-us-0.15` | Vosk fallback (en-in preferred) |
| `data/jester/20bnjester-v1-00/01/02` (22.9 GB tar.gz split) + `jester-labels` (zip of CSVs) | Jester raw |
| `data/clips_jester/{train,val}/{swipe_left,swipe_down,none}/*.npz` (+ `_raw/`, `meta.json`) | Jester landmark clips |
| `data/hagrid/annotations/{train,val,test}/<class>.json` (4.7 GB) | HaGRIDv2 landmarks (no images) |

**Jester extraction result:** train none 7,967 / swipe_down 3,039 / swipe_left 2,468; val 968 / 325 / 279.
8,389 videos dropped (hand visible < 60% of every 1.25 s window; mostly "No gesture" clips with no hand).
Mirroring measured: "Swiping Left" wrist moves image-right (median +0.248, n=2,747), "Swiping Right"
−0.226 → Jester is un-mirrored → every clip flipped to our selfie convention. 36.5 min, 28 workers.

---

## 4. Conventions you must know

- **Camera is mirrored (selfie view).** MediaPipe Tasks handedness labels assume an UN-mirrored image,
  so labels are flipped (`TRACKING.frames_mirrored=True`). Stored handedness = the user's real hand.
- **Clip format** (`learning/dataset.py`): npz with `landmarks (T,21,3)` float32 normalised image coords,
  `timestamps (T,)` s, `handedness` "Left"/"Right", `label`, `user`, `aspect` (w/h). Saved under
  `data/clips/<user>/<label>/...`.
- **Model features** (`learning/features.py`): (32, 21, 5) = wrist-relative shape / hand scale (x,y),
  path relative to first-frame wrist / hand scale (x,y), handedness ±1. x scaled by aspect. Clips with
  > 50% missing frames are rejected; gaps interpolated.
- **Gesture classes** (frozen order): point, pinch_drag, swipe_down, peace, loop, swipe_left, fist, wave, none.
- **Two gesture→command maps exist.** `common/vocabulary.py: GESTURE_TO_COMMAND` belongs to Pavan's old
  2-D canvas demo (`run_demo.bat`, `canvas_app/canvas/`, `demo_cursor.py`, `perception/speech.py`), which is kept but not used by the server.
  **The AR system uses `maintenance/scenario.py: GESTURE_TO_COMMAND`:**
  swipe_down→remove, peace→mark, loop→inspect, swipe_left→undo, fist→reset. pinch_drag = TAP (11 Dec, was
  explode): selects the part under the cursor where the pinch started (or the locked part), or presses the
  action chip / Yes-No button under the cursor. point = target only (hold 0.6 s = lock); wave = switch on;
  thumbs up/down (MediaPipe canned) = yes/no.
- **Commands** (scenario.py): inspect, remove (confirm if gesture-only), replace, tighten, mark, explode*,
  assemble*, next_step*, previous_step*, complete* (destructive, operator-only), undo*, reset* (destructive,
  operator-only). * = no part needed. Each has synonyms used by the keyword parser and the LLM prompt.
- **Parts** (scenario.py, 53): spinner, inlet_cowl, fan_case, blade_1..18, bolt_1..12, booster, hpc_1..3,
  combustor, hpt, lpt, exhaust, egt_1..4, vib_1..2, conn_1..6. Ids are shared with the front end (one mesh per id).
- **Screen coordinates** everywhere are fractions 0..1 of the full app window (x right, y down).
  The hand cursor, the gaze point and the targets the UI reports must all use this same space.

---

## 5. Architecture (what runs where)

```
camera ─► HandTracker (2 hands, perception/hands.py) ─┐
       ─► FaceTracker (pose + blendshapes, perception/face.py) ─► GazeMapper (pursuit model) ─┐
       ─► GestureRecognizer (trained ONNX, learning/recognizer.py) + CannedGestures (perception/canned.py) ─┤
       ─► FaceID thread (ArcFace, security/face_id.py) ─► user / guest / liveness                     │
mic ─► AudioHub + VAD (speech/audio.py) ─► Whisper (GPU) ∥ Vosk ─► KeywordParser + LocalLLM (speech/) ──┤
                                                                                                       ▼
  Runtime (server/runtime.py): episode = speech + gesture within a window; reference time = the deictic
  word's timestamp ("this"), else when the gesture fired; pointer/gaze read from a 10 s history at that time
  ─► evidence (fusion/evidence.py) ─► IntentGate + EngagementToggle (gating/gates.py)
  ─► ScoringEngine.decide (fusion/engine.py) ─► execute / confirm / clarify / ignore
  ─► WorkOrder (maintenance/scenario.py) ─► events ─► FastAPI WebSocket (server/app.py) ─► web UI
```

**Engine decision order** (fusion/engine.py): gates closed → ignore · no command → ignore · command needs a
part and nothing indicates one → clarify (ask target) · voice and pointing each ≥ 0.7 sure of DIFFERENT parts →
clarify ("inputs disagree"; demo scene: HIGH tier only, SAFE commands take the equation's winner, 19 Dec) · top two within margin and together ≥ min_score → clarify · best < 0.20 → ignore ·
operator-only and not verified → ignore (runtime shows why and starts liveness) · destructive, or
confirm-if-gesture-only without a spoken command → confirm · else execute.
**Silent inputs defer:** an input with no opinion on the command or the part uses the weighted consensus
of the others (not uniform), so "mark *this*" + pointing isn't penalised.
**Plausible candidates:** only commands/parts ≥ 15% of some input's best (max 3 commands × 5 parts), so 53
parts don't dilute the margin.

**Speech** (speech/service.py): energy VAD (noise floor + 9 dB, 300 ms pre-roll, 450 ms hangover, 12 s max)
→ Whisper large-v3-turbo (cuda float16, beam 1, word timestamps, initial prompt = a few sentences using the scene's words (`scenario.ASR_PROMPT`), max 128 new tokens; falls back to
cpu int8) and Vosk in parallel → Whisper unless empty/no_speech > 0.8 → rules for yes/no/choice → keyword parser
→ LLM (Ollama structured output, JSON schema with enums of valid commands/part ids, think=False, temp 0,
timeout 4 s, keep_alive 2h). Merge: agreement → conf ≥ 0.9; disagreement → split; pointed → no target;
invalid ids dropped. Keyword targets need exact numbers (blade 7 ≠ blade 17). Latency = end of speech → understood.

**Face ID** (security/face_id.py): 5-point alignment from MediaPipe landmarks → 112×112 → ArcFace →
identify = mean of top-3 cosine sims, accept ≥ 0.45 and lead ≥ 0.05; else guest. Enrollment: 4 samples at
each of 5 poses (front/left/right/up/down), quality checks (eye distance ≥ 28 px, light, sharpness), refuses
a face already enrolled. Liveness: blink + head turn in random order, 6 s per step, same face required.
Honest limit: no depth camera, so a replayed video could pass; say so in the report.
Verified operator = identified, role can sign off, liveness passed this session, face seen < 2 s ago.

**Gaze** (perception/gaze.py): smooth-pursuit calibration: dot path `pursuit_dot(t)` (below) for 14 s,
quadratic head-angle→screen map, lag search 0–0.42 s, 3-pass outlier rejection, sigma = residual std (floor
0.04); then 5 static check dots (1.6 s each, first 0.7 s ignored) → check_error. Saved per user.

```python
def pursuit_dot(t, duration=14.0):          # port EXACTLY to the front end
    u = max(0.0, min(1.0, t / duration))
    if u < 0.45:                             # one big loop
        a = 2*pi*(u/0.45) - pi/2
        return 0.5 + 0.40*cos(a), 0.5 + 0.38*sin(a)
    v = (u - 0.45) / 0.55                    # figure-eight through the centre
    a = 2*pi*v
    return 0.5 + 0.40*sin(a), 0.5 + 0.30*sin(2*a)
# check dots after the pursuit: (0.5,0.5) (0.15,0.2) (0.85,0.2) (0.85,0.8) (0.15,0.8), 1.6 s each
# the pursuit starts 1.0 s after POST /api/calibrate/start returns
```

**Gestures at run time** (learning/recognizer.py): sliding window per hand, temperature-scaled softmax,
fires when a class ≥ tau for consecutive frames, must return to none before firing again; per-user
prototype blending (learning/enrollment.py) if the user recorded their own takes. Model chosen from
`models/gesture/active.json` {"name": ...}, else the first of ensemble/cnn/gru/transformer/stgcn found.
Until trained: MediaPipe canned gestures (fist, peace via hold detector) + heuristic wave detector.

**Database:** `data/app.db`, SQLite 3.49 (built into Python, no service; WAL; `canvas_app/core/db.py`):
tables `profiles`, `faces` (ArcFace embeddings as float32 blobs), `sessions`, `events` (every logged event,
written in batches by a background thread so the camera loop never waits), `trials`. Old
`profile.json`/`face.npy` folders are imported once automatically; if the db can't be opened or a write
fails, profiles fall back to those files (demo never breaks). Look inside: `.venv\Scripts\python -m
canvas_app.core.db`. Gesture clips, models, gaze.json, gesture_protos.npz stay files (training reads them).

**Data written at run time:** `logs/session_<stamp>.jsonl` (every event, incl. each decision's full
equation breakdown + intent features; plain-text backup of the `events` table),
`data/profiles/<id>/{gaze.json, gesture_protos.npz}`, `data/profiles/_guest_gaze.json`, `data/clips/...`, `data/trials/<P>_<stamp>/
{config.json, trials.jsonl, summary.json}`.

API contract for the UI: see `docs/BACKEND.md` (WebSocket messages, REST endpoints, targets message).

---

## 6. Status

### Done and tested
Everything in section 5, plus: maintenance scenario, conflict-trial runner (pink noise via speakers),
Jester extractor, HaGRID loader, Jester pre-training script, LOPO trainer with CUDA + `--extra` mixing +
ablation tags, intent-gate trainer (logistic regression → ONNX, threshold for ≤ 1% false activations on
held-out people; hard safety rules stay on top), weight-network trainer (numpy, starts at rule weights, saved
only if better on held-out people), FastAPI server, `run_server.bat`, `tools\pretrain.bat`, `tools\train_all.bat`.

Tests: 352 total, all pass (19 Dec). Benchmark BENCH_EXIT=0 (ONNX CPU ms: cnn 0.20, gru 0.30,
transformer 0.24, stgcn 1.44).

**First live run (9 Dec, camera + mic + Whisper on cuda + qwen3.5:4b):** all pre-flight items ok except
gesture_model (untrained, expected). Perception 30 fps on mains power. Typed keyword commands ~300 ms to
action. LLM path 1.2-2.5 s end to end (above the 1.5 s target; generation is ~85% of it).
Fixed by the **keyword fast path** (`understanding.keywords_complete`): short, plain, clearly heard commands
with exactly one command and one part (or "this" + pointing) skip the LLM.

**Speech benchmark (9 Dec, `canvas_app.evaluation.speech_bench`, 102 phrasings incl. chatter, negation,
questions, misheard words, pointing):** keywords only 74.5% correct / 7.8% dangerous; **hybrid qwen3.5:4b
97.1% / 1.0%, median 6 ms (52% skip the LLM), p90 1.8 s**; LLM-always qwen3.5:4b same accuracy but median
1.3 s; qwen3:4b 86%, llama3.2:3b 88% (both ~10% dangerous). Keep qwen3.5:4b + hybrid. Two errors were then
fixed (plural part names; wh-questions like "what should I do next" read as orders): re-run **hybrid 99.0% correct,
0% dangerous, median 4 ms, p90 1.8 s** (only miss: the ambiguous "what about this one"). Results: `results/speech/`.

**Face ID adaptation** (`security/face_id.py: FaceAdapter`): while the signed-in user is recognised strongly
(score ≥ 0.55, lead ≥ 0.10 over others, still ≥ 0.40 to the enrolment anchors, good quality, liveness passed),
one new sample may be added per minute, max 10, oldest dropped; enrolment anchors never change. Event `face_adapted`.

**Assistant ("Nova", `canvas_app/assistant/`, 9 Dec).** Open conversation: questions, and small talk when the
name is said or the user faces the screen with the system on, go to `chat.Assistant`: qwen3.5:4b streamed,
grounded in live facts (work order, every procedure step with specs and warnings, part cards of fault/selected/
focused parts, sensor readings, recent actions, user), last 6 turns remembered (forgotten after 5 min or a new
user), interrupted when the user speaks again; fallback text if the LLM is down. Live check: first sentence
0.5-0.9 s, whole answer 0.5-1.3 s; it says "I don't know" for facts it doesn't have (oil pressure, bolt 9's part
number) instead of inventing them, and gives the command words instead of claiming to act. Proactive
(`proactive.ProactiveMonitor`, rules + fixed wording, checked every second): greeting on sign-in, sensor over
limit (with an offer to open the fault), step warnings before a risky step, "fault done, next is ...?" offer,
2.5 s dwell on a faulty part = offer to inspect, 75 s idle = next step. Offers become a `suggest` pending
(yes / thumbs up). "Be quiet" mutes all but safety; "you can talk again" undoes it. Never while busy, needs a
face in view, 25 s between non-safety messages.

**TTS mic pause:** the UI sends `{"type":"speaking","on":true}` / `false` around speechSynthesis; utterances
overlapping that span (+0.6 s echo tail, auto-expire 20 s) are dropped (`speech/service.py: is_own_voice`).

**Responsiveness pass (10 Dec evening, after Varun found the camera "slow and stuck" and Nova "not responsive").**
- Camera: DirectShow gave only 16.7 fps (raw YUY2) on this laptop; Media Foundation gives 30
  (`common/camera.py` tries MSMF first, DirectShow as fallback). The live video is sent by its own thread
  (`runtime._preview_loop`) at the camera's rate with the latest skeleton drawn on, so a slow perception frame
  never stalls the picture (was: every 2nd perception frame, ~7 fps). Face + canned gestures now run in
  parallel with the hand tracker. Measured: video 30 fps, perception 30 fps with nobody in view.
- Hand tracking alone costs 35-45 ms/frame when other apps load the CPU (Cursor, Chrome, a VPN app): close
  them for the demo.
- "Hey Nova" (`speech/live.py`): a free-form Vosk recogniser (US small model) streams partial words while the
  user speaks (UI captions) and spots the name in the first 3 words: on synthetic speech 6/6 wakes, 0/4
  false wakes ("I know...", "now we...", "the novel..."), ~0.1-0.3 s after the name. Wake = stop talking,
  chime, G_toggle on, 8 s window in which small talk reaches Nova. Just "Hey Nova" waits for the request (no
  LLM call). A leading call is stripped before parsing (`understanding.strip_call`).
- Clear wh-questions skip the understanding LLM (it only confirmed "question"): Nova's first spoken
  sentence 0.7 s after a question instead of 2.8 s. Speech bench re-run: hybrid 99.0% / 0% dangerous, 57%
  skip the LLM.
- UI: circular WebGL orb (`web/src/ui/Orb.tsx`, tap = "Hey Nova", or stop while speaking), live captions,
  "Listening…" hint, thinking state as soon as speech ends (`state.speech.processing`).
- Not testable from here: playing speech through the laptop speakers never reaches the mic (Windows echo
  cancellation removes it), so the live voice path still needs a real person. Watch `asr` events:
  they now log `peak_db`, `floor_db`, `dur_s` to tune the microphone.

**Speech accuracy + pointing pass (10 Dec night, after Varun: "voice to text slow and wrong", "can't get the
cursor where I want; when I switch from pointing to loop the cursor moves away").**
- Whisper's `hotwords` (the scene word list) made it much WORSE: 47-107% word errors on quiet speech in a
  benchmark of 20 TTS clips (it continues the list instead of transcribing). Replaced by a natural-sentence
  `initial_prompt` (`scenario.ASR_PROMPT`): 0% errors on 20 held-out phrases at speech -40/-48 dBFS with noise,
  same ~190 ms. It added no hallucinations on noise-only clips (0/12 pass the filter, same as before).
- Vosk is now only used when Whisper is not running. Before, every utterance Whisper rejected as noise went to
  Vosk's fixed command grammar, which forced chatter into commands (live log: 82 of 152 utterances; "delete
  delete", "separate", "clear clear" from side conversation).
- Live Whisper is fast on commands (median 198 ms for < 1.5 s utterances); the 500-600 ms seen in logs were
  6-12 s stretches of conversation. `max_new_tokens=128` stops noise loops ("good good good ...") holding the queue.
- Semantic end of turn: when the live (Vosk) words already form a whole plain command or the answer to a
  question (`understanding.sounds_complete`), the utterance ends after 0.3 s of silence instead of 0.45 s.
- **Point to lock** (`perception/lock.py`): point at a part for 0.6 s (a ring fills around the cursor, soft
  tick) and it stays locked (highlight + "Locked" callout). Gestures, "this", and spoken commands that name no
  part act on it, even after the cursor drifts while forming the gesture; a part named in words still wins;
  pointing at another part for 0.6 s moves the lock; pointing at empty space for 1.5 s releases it; `reset`
  clears it. Demo mode only (the test canvas measures raw pointing). Logged as `info.locked` per decision.
- Cursor now follows the index KNUCKLE (landmark 5) instead of the fingertip (curling the fingers into a gesture
  moved the tip ~10% of the screen), region 0.25-0.75 x 0.22-0.67 of the image (was 0.2-0.8 x 0.1-0.7: less arm
  travel), One Euro min_cutoff 0.8 / beta 0.08. The intent gate's "hand raised" region is unchanged
  (`TRACKING.intent_region`). Untested with a person: tune `cursor_region` in `common/config.py` if the reach
  feels wrong.

**Gesture UX pass (11 Dec, after Varun: "gestures aren't working how I want").** Log of the 10:41 session:
recognition was fine (loop/swipe/pinch/fist at 0.9+), the experience was not: a wave fired 40+ times in 5 min from
normal movement and switched the system off, then 25 gestures were silently ignored ("system is off"); every pinch
exploded the engine; both hands / the return stroke fired a second action; nothing showed what was read.
- Wave only switches ON (`gates.EngagementToggle.on_wave`). A gesture or command while paused gets a toast
  ("I'm paused. Wave or say Hey Nova to start."), at most every 6 s.
- Pinch = tap (`runtime._on_tap`, `scenario.TAP_GESTURE`; event `tap`; UI `lib/handTap.ts`). Uses the trained
  pinch_drag class: a landmark-only pinch detector fired on 9-12 of 36 recorded "none" clips (resting hands), too
  many for a direct action. Not scored by the equation (a direct touch, like a mouse click); logged as action how="pinch".
- Action chips (Remove / Replace / Tighten / Mark) on the selected part's callout; the procedure's next one is
  highlighted. Tap, pinch on one, or say it.
- 1.0 s cooldown across both hands after a gesture is acted on (`GESTURE_COOLDOWN_S`; thumbs and wave exempt);
  the ignored one is logged with `ignored: "cooldown"`.
- Cursor tag ("Loop · Inspect") for 1.5 s after each gesture, gesture guide card (top-left of the 3-D view,
  hand button in the view dock), intent gate "hand raised" area widened to x 0.1-0.9.
- Exploded view: voice ("explode", "open up") or the view dock button.

**Teammate data + stranger training (11 Dec).** Pavan's recordings (two more people, `P01`+`P02` = one
person) imported with `learning/import_pavan.py` (`tools\import_teammate_data.bat`) as `data/clips/pv_person1`
(603 clips) and `pv_person2` (392); 4:3 aspect confirmed from bone lengths. Gaurav (276) gestures differently:
his swipes move the wrist ~0.1 of the frame (theirs ~0.4), his wave is a big arm wave (theirs a wrist wave).
The interim (Gaurav-only) model on them, replayed live: recall 47-48%, wrong 28-30%, false fire on 'none'
66-82%. Two training fixes:
- With < 4 people a whole validation person left each LOPO fold training on ONE person (pv_person1: 7%
  accuracy). Now validation = 20% of every training person's takes (`train.split_holdout`; a take and its
  crops, and 'none' windows of one session/minute, stay together). Final model trains on all 3 people.
- tau calibrated on people the model trained on is too low for strangers. Each fold now replays its held-out
  person at confidence floors `train.TAU_FLOORS`; `select_best` ranks recipes at their best floor and the
  final model gets `--tau-floor`. Probe (cnn, Jester init + 400 Jester/class): floor 0.95 → live recall 54%,
  wrong 15%, false fire 17% (none at the calibrated tau: 57% / 21% / 30%). Pooled confusion: 'none' read as
  swipe_down / swipe_left is the main false fire; point is often missed (harmless: point only aims).
- Honest status: cross-person gesture recognition with 3 people is far from product grade. More people
  (5-8) is the biggest lever; voice + point + pinch stay the reliable path for strangers.
- **Active model 12-17 Dec (replaced 17 Dec by a 6-seed ensemble, see "Strangers at ~90"):** cnn, Jester init + 400 Jester clips/class, trained on all 3 people
  (`--final --tau-floor 0.95` → tau 0.975). Replayed on every recorded take (mostly seen in training, so
  optimistic): pv people wrong 2-4% / false fire 1-4% (interim: 28-30% / 66-82%), recall 53-61%; Gaurav
  85% / 0% wrong (interim 97% / 3%). Weakest: swipe_down (8-40%). Interim kept in
  `models/gesture_backup_interim_11dec`. A full `train_all.bat` run was killed with the 11 Dec session and
  is still to do. A YouTube "hand gesture" playlist was checked: 84 unrelated demo videos, unlabelled, not
  usable.

**Voice in a talkative room (12 Dec, from the 11 Dec 11:39 log: ~200 utterances, nearly all other
people talking, some in another language).**
- Chatter executed "remove EGT probe 2" ("After conversation. If you do have a conversation, there is a
  new number."): the LLM alone read a command. Now (`understanding.py`) an LLM-only command in a sentence
  > 8 words with no command word and no engine word (`part_words - GENERIC_PART_WORDS`) is conversation;
  and a HIGH-tier command only the LLM heard (`keyword_backed` False, no gesture for it) becomes confirm.
- "Undo. Undo." facing the screen was refused (signal 0.234 < 0.25: Whisper word conf 0.44). Now when the
  keyword parser and LLM agree, ASR confidence counts as ≥ 0.7 (`runtime.AGREED_ASR_FLOOR`), and short
  pure commands (only command/part/number/filler words) take the keyword fast path from ASR conf 0.4.
- Lip check: speech is dropped before the LLM when a face is in view for ≥ 60% of the utterance and its
  jaw/lower lip hardly moved (p90-p10 of `runtime.mouth_openness` < `service.LIPS_MIN_ACTIVITY` 0.03; a
  silent face measured ~0.01 on this laptop; mouthPucker/Funnel are excluded: they jump 0-0.69 with no
  speech). Unknown (no face) = kept. Logged as `lips` in every `asr` event: tune from real sessions.
- Speech bench after these changes: hybrid 99.0% correct, 0% dangerous (unchanged). Whisper beam 5 tested:
  no gain in noise (20/20 both), worse with a second talker (16 vs 17/20), +45 ms: stays beam 1.
- WebRTC noise suppression (Google's) has no Windows wheel for Python 3.12 (needs a C++ build); noise
  suppressors keep other people's speech anyway. A cloud model (Gemini Live) would need internet + key.
- Gesture intent region widened to x 0.05-0.95, y to 0.85 (+0.25 margin in the runtime): swipes at 0.97-0.99
  confidence were rejected as "hand outside the active area".
- `logs/trace_<session>.jsonl`: cursor, pointing, hover part, lock, dwell, each hand's wrist/cursor at ~15 Hz,
  to diagnose how pointing feels.

**Cursor + loop pass (12 Dec afternoon, from the 12 Dec session log + trace: "loop doesn't loop what I want").**
- Trace (28.6 min): two hands in view 77% of the time; the cursor followed the resting right hand (wrist y
  0.62-0.80) while Varun pointed with the left, so it sat at the right/bottom edge ~30% of the time. Now the
  **active hand** drives the cursor (`hands.HandTracker.order_active`): the raised or pointing hand
  (`hand_activity` = height, +0.12 if pointing) takes over after 0.25 s with a 0.06 lead; ties go to the
  dominant hand. Each hand's cursor region is shifted 0.1 towards its own side (`TRACKING.cursor_hand_shift`).
- Loops landed on the wrong part: the loop motion itself moved or released the lock. A gesture's t_ref is now
  its START (`g.times[0]`), the lock is read from a lock history at that time and restored if the motion
  changed it.
- Sure, fast swipes (conf ≥ 0.95) were rejected as "too fast": limit 30 instead of 12 for them (`gates.py`).
- A wave while already on is ignored (logged `ignored: "already on"`).
- Nova told Varun to remove blade 7 after it was replaced: its facts now list done steps and part status
  (`scenario.context_text`), and the prompt says never to repeat a done step.
- Captions show "Listening…" while talking (rough live words were confusing); chatter is not captioned.

**Wake word + hearing + sticky pointing (12 Dec, after Varun: "make Hey Nova like Hey Google, don't
always listen"; "it can't tell titan from tighten"; "still hard to get the cursor where I need").**
- **Wake-word mode (default):** speech is acted on only if it starts with the name ("Hey Nova, inspect
  blade 7"), comes within 8 s after a bare "Hey Nova" (one request per call), or answers an open question
  (yes / no / which one, Nova's offers). Everything else is dropped in `speech/service.py: _wake_gate`
  BEFORE the LLM (logged `dropped: "not called"`), so room talk costs nothing and shows nothing. Orb tap =
  "Hey Nova". Gate: `runtime.speech_open`. Old behaviour: `--always-listening`. Only filler words may come
  before the name ("I told Nova..." is not a call); "Hey Noah/Nover/Novo" count as the name after a call
  word (`live.canonical_call`). Idle UI hint: "Say “Hey Nova”".
- **Misheard words** (`understanding.MISHEARD`, applied before parsing, LLM and caption): titan → tighten
  (12 Dec log: "Titan fan blade 7" ran inspect), bold → bolt (benchmark: "tighten bold 4" went to blade 4).
- "Go to EGT probe 2" was refused 3 times (LLM read next_step, signal 0.18): "go to", "open", "select",
  "pick", "find", "show" are now inspect synonyms ("open up" stays explode; a word inside a matched phrase
  is not counted again, `KeywordParser.all_commands`). Speech bench: hybrid 99.0% / 0% dangerous.
- **Sticky hover** (`perception/lock.py: StickyHover`): the 12:02 trace (active-hand cursor working: left
  hand 88%, edges 2%) still had the hovered part changing every 0.27 s (median) between neighbouring blades
  (~0.04 apart, cursor wobble p90 0.035). The part under the cursor now holds until the cursor is 1.6× its
  hover radius away, and a same-size neighbour must be 0.015 closer to take over; a smaller part on top of
  a bigger one still wins at once. The UI highlight uses it (`state.lock.hover`), so what is lit is what a
  gesture or the lock will use. Synthetic ring test: > 3× fewer changes.

**Nova as an agent (12 Dec, Varun: "make Nova like Jarvis, a full agentic AI, not just one that works").**
- Nova now acts with tools (`assistant/tools.py`, Ollama tool calling on qwen3.5:4b): `do_action` (any
  command + part), `part_info` (part number, status, sensor, fault + steps), `add_note` (into the report),
  `set_view` (X-ray on/off, home camera; UI event `view`). Up to 4 tool rounds per request
  (`chat.Assistant._agent`), sentences still streamed; while a tool runs the UI shows what it is doing
  (`assistant` state `acting`, e.g. "Tighten fan case bolt 4").
- Same rules as voice (`runtime._agent_action`, run on the decision loop via `_on_loop`): sign-off/reset only
  for the verified technician (starts the face check), irreversible steps and HIGH-tier steps the user did
  not name in words open the normal confirm sheet (the model is told "Waiting: ..."), "this/it" = the
  locked / pointed part, else it asks which part.
- Routing: questions, small talk and multi-step requests ("tighten bolt 4 and then mark it", a command
  plus "then"/X-ray/note) go to Nova; a single plain command keeps the fast fused path (voice + pointing).
- Live check (real model, no camera): two actions in a row 1.9 s, explode + X-ray 1.5 s, part status 0.9 s,
  note 1.4 s, general knowledge 0.4 s, next step / undo ~1.1 s. Fixes found on the way: one context size
  for every LLM call (`llm.NUM_CTX` 8192; a different size made Ollama reload the model, 10 s and a
  fallback answer; the agent prompt is ~3.2k tokens); the model asked "do you want to proceed?" instead of
  acting (prompt: never ask first, the app confirms risky steps); it copied a "[actions: ...]" memory note
  into speech (removed; recent actions are in the facts; bracketed text is never spoken).
- Limits: a 4B local model: general knowledge is OK for short questions but not expert-level, and it has
  no internet (no weather, news, web search).

**"Nova isn't responsive at all" (12 Dec, 13:16-13:20 log).**
- 5 "Hey Nova" in a row were dropped by the hallucination filter (Whisper word confidence 0.10-0.34, but
  -26..-30 dB: clearly the user) and the live Vosk spotter missed them: no chime, no answer. Now a call is kept
  if ≥ -42 dB and conf ≥ 0.08 (`service._loud_call`); more spellings of the name (`live.NAME_SOUNDALIKES`);
  the `asr` event logs `live` = what the Vosk spotter heard (tune the spellings from it).
- Every addressed request first waited 1.9-2.6 s for the interpretation LLM, then Nova. Now (wake-word mode)
  anything addressed that is not a plain fast-path command goes straight to the agent
  (`interpret(agent=True)`, source "agent"; typed text too). Plain commands keep the fused fast path.
- "Can you fix the whole EGT probe 2 thing yourself?" got "I cannot perform repairs": prompt says it can,
  plus `do_step` (the fault's current procedure step with its own action), next/previous step at most once
  per request (it once "fixed" a fault by pressing next step 5 times), temperature 0 (same request, same
  actions), "act first, talk after". When an action needs the user's OK, Nova stops and says a fixed
  sentence ("To remove EGT probe 2, say yes or give a thumbs up.") instead of claiming it was done.
  Questions ("what should I do next?") get look-up tools only (`ask(read_only=True)`): the model had
  answered it by running next step and opening a remove.
- Live (3 runs each, identical): fix EGT 2 → inspect + confirm remove 1.1-1.4 s; loose bolt 1.1 s; check
  probe 3 → inspect 1.2 s; tighten + mark 1.8 s; small talk 0.3 s; exploded view 0.7 s; what next 0.5 s
  (no action); mark + note 1.8 s.

**Fixes from the 12 Dec 13:31-16:12 session + Jarvis work (13 Dec).**
- DANGEROUS, fixed: a Whisper "Thank you." from faint room noise (-55 dB, word conf 0.71) confirmed
  "remove EGT probe 2". Now (1) a yes/no/choice counts only if the speech started at most 0.5 s before
  the question appeared (`runtime.answers_pending`, also in the wake-word gate `speech_open`), (2) an LLM
  "confirm" needs an affirmative word (`understanding.AFFIRM_WORDS`; "thank you" never is), (3) "thank you",
  "bye", "you" below -46 dB peak are dropped as noise (`SpeechService.quiet_filler`).
- Face ID flipped Gaurav <-> Guest every few seconds (scores 0.21-0.62 vs accept 0.45), restarting the face
  check and blocking sign-off. Now the signed-in person stays while their own score is >= 0.30 and still the
  best (`runtime.FACE_KEEP_SCORE`), Guest takes over only after 12 identifications in a row
  (`FACE_GUEST_FRAMES`); back within 30 s keeps the conversation (`FACE_RETURN_S`) but NOT the face check.
  Security review: the relaxed keep-score only stops the on-screen flicker; sign-off/reset need liveness this
  session AND a full-strength match (>= 0.45, `res.user`) in the last 3 s (`FACE_STRICT_S`, `operator_verified`).
- "loop" fired on a still pointing finger (0.98) and inspected the wrong part. Replay of all 1,265 takes:
  every real loop moves the fingertip >= 2.7 hand lengths, the 10 bad ones <= 0.8. The recogniser now needs
  motion for motion gestures (`recognizer.MOTION_MIN`: loop fingertip 1.5, swipes/wave wrist 0.3); a refused
  window does not start the refractory period, so replay recall is unchanged (54 loops, now all real).
- The lock was refused because the raw nearest-part test (HP turbine) disagreed with the lit part (EGT probe 2).
  Lock checks now use the lit (sticky) part (`PointerSample.hover`, `_hover_of`); a lit part smaller than the
  part the cursor maths prefers wins (`_lit_wins`); same-size neighbours keep the "which one?" question.
- "Now replace it" right after removing EGT 2 asked "which part?". "It"/a bare command with nothing pointed,
  locked or named now means the part acted on in the last 60 s (`_referent`, decision `info.referent`).
  Naming the part while "which part?" is open takes the keyword fast path (was 2.6 s via the LLM, which lost
  the part and let the question expire).
- `asr` events of dropped speech were only sent after the next accepted utterance (hours late, out of
  order): the speech pump now drains them every 0.2 s.
- Toast for an unverified reset said "Sign-off needs..."; now names the action.
- **Coach** (`proactive.COACH_TIPS`): the same difficulty twice within a minute -> one fixed tip
  (speaking without "Hey Nova" while the person in front's lips move and the words hold a command
  (`asr.missed_call`); asked "which part?"; parts too close; not heard; unsure gesture). At most every 3 min
  per kind, 3 per session, not while muted. Guest greeting in wake-word mode says "Say Hey Nova".
  Greeting by time of day.
- **Jobs carry on** (`runtime._continue_job`): "Hey Nova, fix the hot EGT probe" -> after each yes to a risky
  step the next steps run without a model call, stopping at the next consent or at sign-off (verified
  technician only). Nova's facts include the app's last decision in plain words (`chat.decision_text`), so
  "why did you ask me that?" gets a real answer.
- **The job survives a restart**: saved to `data/workorder.json` after every change (atomic), resumed at
  start; `--fresh-job` starts a new one. A damaged file = fresh job.
- **Video importer** for friends' gesture videos (`learning/import_videos.py`, `tools\import_videos.bat`,
  videos in `data\videos\<name>\point.mp4 ...`, filming guide sent 13 Dec): MediaPipe per frame, reps cut
  where the hand leaves view, raising/dropping the hand trimmed, best window per rep, mirroring from the
  swipe_left direction or the right-then-left hand order, clips to `data/clips/vid_<name>/`, then a
  stranger test of the active model on them (`results/import/<name>.json`). `--delete-videos` keeps the
  privacy promise. Checked on rebuilt "videos" of real takes (mirroring, hands, counts right; replay recall
  as on the originals) and on a real video (763 frames in 14 s).
- Speech bench after these changes: hybrid 99.0% correct, 0% dangerous (unchanged).
- **Reminders and timers** ("Hey Nova, remind me in 10 minutes to re-check the torque", "set a 30 second
  timer", "forget the timer"): tools `set_reminder` / `cancel_reminders` (`assistant/tools.py`), kept in
  `runtime._reminders` (max 5, up to 4 h, not saved across restarts), said when due even while muted; one
  that names a part offers to open it ("... Shall I open it?" = a `suggest` pending). The setup-screen
  "Reset work order" also clears reminders and the part "it" refers to (`runtime.forget_visitor`).
  (topic `reminder`, waits up to 15 s for Nova/TTS to finish), listed in Nova's facts. Words about later
  (`understanding.LATER_WORDS`: remind, timer, minutes...) never take the fast path, so "remind me in 5
  minutes to check bolt 4" is not done now. Live findings fixed on the way: the model set a reminder and
  then cancelled all of them unasked (cancel is now only offered when the user's words say cancel/forget/
  stop..., `tools.CANCEL_RE`, and refused otherwise), and it once called the same tool 5 times in one request
  (an identical call is never run twice per request, except `do_step`; if the model then says nothing, the
  tools' own Done sentences are spoken). Agent regression (8 requests x 3) unchanged.
- Wake word: the call heard as one word ("hanover" from the live spotter, "Hand over." from Whisper) counts
  as "Hey Nova" (`live.MERGED_CALLS`; "hand over" only as the whole utterance). Nova's facts carry the date.
- **Help for a lost stranger:** "help", "I'm lost", "how does this work", "what can I say" (`chat.is_help_request`)
  go to Nova read-only (live: "help" made the agent inspect fan blade 7); the prompt's how-to-use text was
  corrected (start with "Hey Nova" or tap the orb, point and hold to lock, fist = reset the whole job,
  technician only). Answers never start with Nova's own call ("Hey Nova, ..."). First command said without
  the name while the person's lips move: an on-screen hint at once ("Start with “Hey Nova”..."), at most
  every 20 s; the spoken coach tip stays for the second time.
- Spoken answers stop after 4 sentences (`chat.MAX_SPOKEN_SENTENCES`; live, "give me a status update"
  read a whole list), line breaks flattened; a status update = open faults + next step in two sentences.
  "Which fault is the most urgent", "what torque does bolt 4 need" (which/what + noun + is/does...) are
  questions (look-ups only). Speech bench: hybrid 99.0% / 0% dangerous, keywords alone 80.4%.
- Questions from the fused path are said aloud in a few words (`runtime.question_text`, topic `question`):
  "Remove EGT probe 2?", "Which part to remove?", "Fan blade 7 or Fan blade 8?". Before, only the sheet appeared, so a
  user looking at their hand missed it. Short on purpose: speech overlapping the app's own voice is dropped
  as echo, so a long prompt would swallow a quick "yes". Agent questions keep their own Waiting sentence.
  A spoken command too faint to act on (signal gate) gets "Sorry, say that again?" aloud and an 8 s window
  in which the repeat needs no "Hey Nova" (was a silent toast, and the repeat was dropped as not called).
- Every on-screen instruction now matches wake-word mode: start screen "How it works", gesture guide and
  coach tips all say "Hey Nova, ..." (they taught bare commands, which are dropped); the status pill after
  switching on no longer says "wave again to pause" (a wave only switches on since 11 Dec). A soft two-note
  sound plays on every action carried out (`tts.doneSound`), a three-note chime when a reminder is due.
- Nova moves the 3-D camera: `set_view` zoom_in / zoom_out / turn_left / turn_right / turn_around (+ X-ray,
  home); `view` event fields `zoom` (+1/-1) and `rotate` (degrees), `viewState.zoom/rotate` in the UI. Live:
  "zoom in", "turn the engine around", "show me the back", "rotate it to the left" all right, 0.8-1.7 s.
- Nova's prompt 4,060 -> 3,420 tokens: the 53-part enum only in `do_action` (`part_info` / `add_note` take
  the id as text; `runtime.resolve_part` also accepts "fan blade 9", "Blade-9"). Measured: prompt evaluation
  831 -> 716 ms per model call (each agent round is one call). Ollama's prompt cache only helps an identical
  prompt with this hybrid model (42 ms), not a shared prefix, so moving the live facts would not help.

- **Conflict trials were broken by the wake word (fixed 13 Dec, before any real session):** test mode still
  required "Hey Nova", so every voice trial ("mark target 4") would have been dropped as not called, and
  typed/multi-step speech went to Nova's agent instead of the scored fusion. Now the wake gate and the agent
  route apply only in the demo scene (`speech_open`, `agent_fn`, typed text). A session also switches the
  system on (a paused system made every trial "missed"). Step-by-step for running trials with friends:
  `docs/TRIALS_GUIDE.md`.

- **Nova never goes silent and stops saying a bare "I don't know" (13 Dec):** general questions (science,
  history, maths, how engines work) are answered from the model's own knowledge, approximate figures marked
  as such; job data (part numbers, torques, readings) still only from the live facts, else it says where to look.
  A model failure mid-answer keeps the sentences and actions already done (`chat._agent`/`_stream`); broken
  tool-call JSON becomes an empty call (`llm.tool_args`); with the model down, `runtime.offline_answer` answers
  from local data (help, part card, time, open faults + next step). Agent regression unchanged (10 requests x 2).
- **Nova's cloud brain (13 Dec, `assistant/cloud.py`):** when an Anthropic API key is set and the internet works,
  Nova (chat + agent tools) runs on Claude (`claude-opus-5-5`, effort low, server-side refusal fallback
  on); every request falls back to the local qwen3.5:4b the moment Claude fails before speaking (no internet,
  no credit, timeout 3 s connect / 15 s read), Claude is then skipped for 60 s and re-checked in the
  background (free Models API call). Speech understanding and the fused fast path stay local. Sent: the
  question, last turns, the job facts; never audio/video/faces, and enrolled people's names are replaced
  by "the technician". Pre-flight item `assistant_brain`; answer `source` "cloud" / "llm" / "fallback".
  Key: `tools\set_claude_key.bat` (stored with `setx` as `NOVA_ANTHROPIC_KEY` in the Windows user environment, not in the repo;
  its own name so Claude Code never picks it up).
  `--no-cloud` = local only. Not yet measured live (no key on this laptop yet): latency per agent round.
- **Free cloud brain (16 Dec, `assistant/free_cloud.py`):** no Claude key yet, so Nova can use a large open model on a
  free API tier (Groq by default, e.g. gpt-oss-120b / Llama 3.3 70B; Google Gemini's OpenAI-compatible endpoint
  too). `cloud.CloudChain` tries Claude, then the free model, then local qwen3.5:4b; one that fails before speaking
  (offline, free limit reached: HTTP 429) is skipped for 60 s. Same privacy rule as Claude (names redacted, only
  question + turns + fictional job facts; free tiers may keep prompts). Key: `tools\set_free_key.bat` (setx
  `NOVA_FREE_KEY`, `NOVA_FREE_URL`; optional `NOVA_FREE_MODEL`). Model picked from the provider's list
  (`pick_model`, never an embedding/speech model). Live (Groq key set 16 Dec): gpt-oss-120b, 0.4 s to a
  first word; "fix the whole EGT probe 2 thing" -> inspect + confirm remove in 3.4 s. But Groq's free tier is
  100 requests/day and 8,000 tokens/min for every model, and one agent request (~3,400 tokens per round, 2-4
  rounds) uses most of a minute: the 2nd request in a row got HTTP 429. So two free slots: slot "2" (Google
  Gemini, much higher token limits; `NOVA_FREE2_*`) is tried before slot "" (Groq, `NOVA_FREE_*`);
  `set_free_key.bat` option 2 fills slot 2. Free limits count per MODEL (Gemini: 20 requests/day each), so each
  slot rotates (17 Dec): a 429 marks that model spent until its limit resets (read from "retry in 14h1m14s",
  `retryDelay` or `retry-after`; else 1 h for a daily quota, 60 s otherwise) and the next offered model of
  `PREFERRED` answers (`model_order`, up to 6); a 400 with `reasoning_effort` is retried once without it.
  All spent = slot not ready, next slot / local at once. Live: gemini-3-flash-preview spent -> gemini-2.5-flash answered.
- **Nova online (17 Dec, `assistant/web.py`):** tools `weather` (Open-Meteo, no key; the place named or remembered,
  else "here" = the browser's location after the user allows the browser's own prompt (`location_request` event ->
  UI `navigator.geolocation` -> WS `location`; kept for the visit only, a refusal is not asked again that visit;
  `runtime._weather_here`; waits only 2.5 s, then Nova says "allow location at the top left, or tell me your
  city" and the weather follows on its own when allowed: live, a 20 s wait for an unseen prompt cut answers to
  "I don" / "Live data"; once allowed, the page sends the location quietly on connect; tool time no longer
  counts against the answer's time limit), else `NOVA_CITY`, else Nova asks; never a guess: a "London" example in the tool
  description made the model answer London's weather to a user in Bengaluru), `news` (Google News RSS, no key; edition from `NOVA_REGION`, else the time
  zone: India), `web_search` (Tavily if `NOVA_SEARCH_KEY`, free 1,000/month; then Gemini Google Search grounding,
  which has NO free allowance on the current key: 429 on every model; then a Google News search of the question).
  All three are look-ups (offered to questions too), cached 10 min, never raise ("Failed: ..." -> one plain
  sentence), off with `--no-cloud`. Key/city: `tools\set_search_key.bat` (check: `python -m tools.check_web`). Live:
  weather 4.3 s, news 3.5 s end to end on Gemini. Also fixed: Nova said "I run offline" while answering from Gemini
  (prompt wording), and Claude was retried every 60 s with no key set (now only `NOVA_ANTHROPIC_KEY` is used).
- **Wake-word mode, small talk needs the name (17 Dec):** speech heard only because a question was open is an
  answer or nothing; facing the screen no longer sends it to Nova ("I should still have it somewhere here" during
  Nova's offer made the agent open a part). `--always-listening` keeps the old facing rule.
- **Self-learning (17 Dec, `canvas_app/selflearn/`; Varun chose: all four loops, learn from EVERYONE incl. guests,
  nightly automatic).** Only with logging on; `--no-learning` = off. Pre-flight item `learning`; the start screen
  says it learns from use (hand points + spoken commands kept on the laptop).
  - Nova's memory (`memory.py`, tools `remember` / `forget_memory`, `data/learned/memory.json`): per signed-in
    person + "workshop" facts; a guest's memories last one visit (`new_guest` on a new guest / reset); forget only
    when the user's words ask (`FORGET_RE`). Live: remembers, uses the remembered city for the weather, forgets.
  - Misheard words (`words.py`): a failed spoken command ("say that again", no command) and a working repeat
    by the same person within 12 s -> one-to-one word swaps onto command/part words; learned after 3 repeats
    (5 for HIGH-tier words), never onto sign-off/reset/yes/no; applied in `understanding.fix_misheard`
    (`set_learned_misheard`), `data/learned/words.json`.
  - Outcomes (`tracker.py`, fed by `_decide` and the `pending` / `action` events): executed and not undone in
    15 s, confirmed, or the chosen option = right -> `data/learned/outcomes.jsonl` (trials format, `gt_key`);
    undone / answered no = wrong. A trained gesture behind a right decision -> clip of that gesture, behind a
    wrong one -> "none" clip, `data/clips/auto_<person>/` (guests: `auto_guest_<date>`), landmarks only,
    max 300/day, 60 per gesture.
  - Nightly (`nightly.py`, `tools\nightly_learn.bat`, scheduled by `tools\install_nightly.bat` as Windows task
    "Nova nightly learning", 3 am, mains power only, wakes the laptop; installed 17 Dec;
    `uninstall_nightly.bat` removes it): skipped while the app runs (port 8765); with >= 40 new clips it trains
    the live recipe (6 cnn seeds + ensemble), scores it with `stranger_eval.fit_strangers` and puts it live only
    if recall / precision / ignored are each >= live - 0.005 and the sum is higher (backup
    `models/gesture_backup_nightly_<date>`, last 3 kept; intent gate retrained); then `train_weights --live`
    (saves only if better on held-out people). History: `data/learned/nightly.json`; log `tools\nightly_learn_log.txt`.
  - Fixed on the way (live): Gemini's stream sends tool calls without an index, so two calls were glued into
    "rememberremember" and the next request failed (`free_cloud._call_index`); a model repeating a sentence
    ("...light wind.Clear, ...") is never spoken twice (`chat._without_repeats`).
- **Two hands hold the engine (17 Dec, Varun: "a gesture to zoom in and out and move left right").**
  `perception/grab.py: TwoHandGrab`, rule-based (the trained classes are frozen): both hands open (>= 3 of 4
  fingers extended), raised (wrist y <= 0.85), about level, >= 1.6 hand sizes apart, held STILL 0.5 s (each palm
  within 0.035) = grabbed; then pulling apart / pushing together zooms (4.5 steps per e-fold of distance), moving
  both sideways turns (260 deg per image width), up / down tilts (160 deg per height), like a mouse drag; a hand
  closed / dropped / gone 0.3 s = let go. Why the hold-still: a relaxed resting hand reads as open on 58% of
  recorded "none" frames and no hand-shape measure separated it from a deliberate palm; still + open + raised
  for 0.5 s happened in 18.5% of one-hand "none" windows (both hands at once: not measurable, all clips are
  one hand: try it live). Demo scene + system on only. While held and 0.8 s after, other gestures are ignored
  (`gesture` event `ignored: "moving view"`). Events: `grab` {on} (logged), `view_move` {zoom, rotate, tilt}
  ~15/s (not logged); `state.grab` {active, arming}. UI: `viewState.tilt`, "Holding the engine" chip
  (`Overlays.GrabChip`, with a fill bar while holding still), guide row, Nova's help text.
  Trained open-hand detector (Varun: "train it on Jester, HaGRID, IPN, as good as the others";
  `learning/train_open_hand.py`): MLP 44-64-32-1 on HaGRIDv2 landmarks (open = palm / stop / stop_inverted /
  four, closed = the other 30 classes incl. no_gesture), people split 80/20 by user id, mirror- and size-
  invariant features (`grab.open_features`), numpy weights `models/grab/open_hand.npz` (rule = fallback).
  Test people (39,190 hands): recall 0.998, precision 0.970 (finger rule: 1.000 / 0.313); only relaxed
  no_gesture hands still read open (8%). Our recordings, share read as open: none 0.04 (rule 0.58), fist 0.04,
  point 0.08, wave 0.63. Accidental starts on IPN strangers (`evaluation/grab_false_starts.py`, 120 videos,
  65 min of non-gesture activity, ONE hand open + raised + still 0.5 s = upper bound for two hands): 0.40/min
  (rule 2.89/min); IPN's deliberate open-palm gestures arm 9-14/min. Jester has no two-hand open-palm class and
  no public set has this gesture, so the motion part (zoom / turn) is tracking, not recognition: not trained.
- **Pointing + conflicts (19 Dec, from the 02:26 rehearsal; Varun chose "equation decides, risky asks").**
  Trace: aiming at fan blade 7 for ~50 s, the lock jumped between blades 6 / 7 / 8 ~15 times and fan case <->
  blade 8 (blades ~0.04 apart, cursor step p90 0.025). Now: precision cursor (`CursorMapper._precise`, config
  `cursor_precision_gain` 0.4: a slow hand moves the cursor 40% as far, a fast one fully and back onto the finger,
  never more than 0.06 off it); moving an existing lock needs 1.7 x the dwell (`lock.MOVE_FACTOR`); 4 lock changes
  in 10 s -> a toast suggests zooming in or naming the part (`runtime._aim_hint`). Conflicts: voice "inspect fan
  blade 7" while pointing at the combustor asked "which one?"; Varun: the equation should decide. In the demo
  scene a clear voice-vs-pointing conflict on a SAFE command is now settled by the equation (voice's higher weight
  usually wins; reason "inputs disagreed: the equation chose", `extra.conflict_resolved`); HIGH-tier commands still
  ask (`engine.DEMO_CONFLICT_ASK_TIERS`). The test canvas keeps asking on every conflict (the trials are designed
  around it) and `trials_eval` re-decides the trials with the demo policy as method `equation_resolves_safe`.
- **Live test 18 Dec 18:37 + fixes 19 Dec (Varun: "gaze is backfiring: keep it, no priority"; "still some
  ambiguity").** (1) Gaze: base weight 0.2 -> 0.1, and gaze is used (fusion, focus, reticle) only after a
  calibration whose check passed (error < 0.14, `runtime.gaze_trusted`); the session's "poor" one (0.41) had
  carried 37% of a decision. (2) The learned intent gate rejected 6 deliberate loops / swipes (0.86-0.99): a hand
  lost for a frame made the speed features NaN -> p NaN -> "incidental". `motion_features` skips lost frames and
  the learned gate falls back to the rule gate on any non-finite input. (3) Answering "which part?" with just the
  part ("EGT probe 2.") went to the LLM (3.5 s), lost the part and the question expired: a lone named part while a
  question is open takes the keyword fast path. (4) The face check failed twice (12 s for both steps; the turn had
  to come back within 6 deg): now 8 s per step, turn 12 deg, back within 9 deg, easier blink. (5) Nova invented a
  "sign-off page" and a "certification course": the prompt says the app is one screen and verification = the
  face check, the facts say whether it was passed, and a `verify_identity` tool starts it. (6) Security review of
  the 18 Dec push: internet text (news, search) is marked untrusted and only look-ups are offered after it, tools
  not offered in a round are never run, and the relaxed Face ID keep-score holds only 20 s after a full match
  (`FACE_KEEP_WINDOW_S`). (7) The short prompt is only for questions / small talk ("sort it out" stays a job
  request). (8) Two-hand grab replay on IPN with both hands tracked (`grab_false_starts --two-hands`, 42 min CPU):
  0 accidental grabs in 65 min of non-gesture activity (both hands in view only 6% of that time). (9) Deployment:
  `docs/DEPLOY.md`, `tools\start_kiosk.bat` (server minimised + Edge app window full screen),
  `tools\install_autostart.bat` / `uninstall_autostart.bat`; `run_server.bat` honours `NO_BROWSER=1`.
- **Noisy room (19 Dec, Varun: "the room is noisy, make Nova listen better").** Two sessions that morning, ~650
  utterances, mostly other people: 392 dropped as low confidence and 43 as repetition loops, among them the user's
  own orders heard RIGHT ("Undo." 0.06, "Next step." 0.005 at 18 dB above the room, "Show me the booster." 0.03;
  "Undo. Undo. Undo. ..." loops). Whisper's word confidence collapses on short words in babble. Now
  (`service._rescue`) a flagged transcript is kept when it is loud (peak >= -44 dB and >= 8 dB above the floor) and
  its words are one plain order, optionally after "Hey Nova"; a loop of one phrase is collapsed to it
  (`asr.collapse_repeats`, a trailing "Thank you." ignored). The wake-word / look-to-talk gate still decides
  whether it is acted on (always-listening: only with the lips moving); a rescued plain order takes the keyword
  fast path; a rescued HIGH-tier order is confirmed first (decision reason "heard through noise: confirm").
  Replay of the 436 flagged utterances: 22 rescued, all the user's orders, no chatter. `asr` events carry
  `rescued`. "take me to" = inspect. A headset mic is still the biggest single gain in a loud room.
- **Live test 18 Dec 17:59 (on battery, ~8 fps): "the grab isn't read as well as the others, Nova not responsive".**
  Log: twice "Hey Nova" then the request was dropped by the lip check ("lips still 0.021/0.022", -31 dB, Whisper
  conf 0.55-0.85): Nova looked dead. The lip check no longer applies to speech addressed to Nova (the name in
  it, or right after a call: `service._called`, runtime `called_fn`). Grab: 9 grabs of 1.4-6.9 s each, let go
  by single missed frames (0.3 s = 2 frames at 8 fps), turning only 12-23 deg, and raising the hands fired a
  swipe_left that ran UNDO. Now: per-hand open score smoothed with hysteresis (stays open down to 0.5 x the
  threshold), a missed hand < 0.25 s doesn't restart the hold, let go after 0.5 s, once held the hands may come
  close (zoom out) or low (wrist <= 0.97) without letting go, gains 6.5 zoom / 420 deg turn / 240 deg tilt;
  gestures are ignored while arming, a gesture-only episode waits while both hands are arming, and one from the
  1.5 s before a grab starts is dropped (`runtime._on_grab_start`).
- **Faster answers (17 Dec, Varun: "it's taking too long").** Live log: a weather question took 10-15 s (two
  model rounds on the ~4k-token agent prompt; gemini-2.5-flash waited 4-10 s for a first word on it, ~1 s on a
  short prompt). (1) Plain weather / news questions are answered by the app itself (`assistant/quick.py`,
  `runtime._quick_for`): place from the words ("in Pune", "Pune weather"), else the browser's location, else a
  city in Nova's memory, else `NOVA_CITY`, else it asks for the location without waiting; "tomorrow" = tomorrow's
  forecast; news = 3 headlines without sources. Two places, other days, reminders, part words -> the agent as
  before; a failed look-up -> the agent. `assistant` source "web". (2) Questions with no engine / job / app word
  (`runtime._about_job`, unsure = job) get `chat.GENERAL_PROMPT` (persona, time, memory, reminders) and only the
  web / memory / reminder tools. (3) Web connections opened at start (`WebTools.warm`), kept alive 2 min.
  Live, typed, gemini-2.5-flash: weather Chennai 2.6 s (new city), Delhi tomorrow 0.5 s, cricket news 0.2-1.1 s
  (was 3.4-3.7 s), "who wrote Hamlet" 1.0 s, moon distance 1.0 s, "what should I do next" (full prompt) 1.7 s.
- **Look to talk (15 Dec, from the 12 Dec 13:31-16:12 log: 131 utterances, 11 acted on; "Hey Nova" heard
  as "angela", "handler", "hanover", "reno"; orders said facing the screen dropped as "not called").** In
  wake-word mode a short plain order counts without the name when the person in front faces the screen
  (>= 60% of the utterance |yaw| <= 35, |pitch| <= 30, `runtime.facing_screen`) and their lips move
  (>= `LIPS_MIN_ACTIVITY`); also "help" / "I'm lost". Plain order = `understanding.plain_order`: one command,
  <= 6 words, only command / part / number / "this" / filler words, no negation, question or "later" ("I told
  him to remove it later", "let me open the door" stay talk). Questions, small talk and longer requests still
  need "Hey Nova". No face or no camera = no look-to-talk. `transcript` events carry `look_to_talk`; status
  counter `look_to_talk`. All hints (start screen, idle caption, gesture guide, coach tip, toast) now say
  "look at the screen and say it, or start with Hey Nova".
- **Public datasets in full (16 Dec, Varun: "use the whole datasets of both").** No public dataset has all 9 of
  our gestures (loop and pinch_drag exist nowhere at scale), so each source covers what matches:
  - HaGRIDv2 still hands -> held-pose clips (`learning/hagrid_clips.py`, `data/clips_hagrid`, 22,855 clips from
    ~22,000 people: point 4,855 (one + point), peace / fist / none 6,000; none = 14 shapes such as palm, call,
    three, like; look-alikes of ours (ok, grip, thumb_index, two_up, mute...) are never used as none). Photo
    orientation (portrait / landscape, not recorded) from the palm shape vs our own palms (only clear hands kept:
    93-100% right on point / peace / fist re-cast photos), hand side from chirality as in our recordings, and the
    motion of a random real recording of the same gesture + tracker-like jitter. Replay check: the 12 Dec model
    (never trained on HaGRID) read them peace 34%, fist 42%, point 10%, almost never a wrong class.
  - Jester second pass (`jester_extract --set more`, `data/clips_jester_more`): Shaking Hand -> wave 4,146,
    Turning Hand (counter)clockwise -> loop 6,128 (windows 22 frames ~1.8 s; mirroring from the base pass).
  - IPN Hand (50 people at their own PC webcams, CC BY 4.0, `learning/ipn_import.py` -> `data/clips_ipn`):
    B0A point, G05 swipe_left, G04 swipe_down, none = D0X non-gesture + throw up/right; clicks, zooms and
    two-finger pointing are left out. 120 of the 200 videos downloaded (30 of 50 people; Google Drive's
    quota blocked videos04/05): train point 1,169 / none 516 / swipes ~80 each; test (official split, other
    people) point 491 / none 342 / swipes 36 each. Mirroring measured from the throw directions (flip).
  - `train --extra` takes several folders, each with its own cap (`data/clips_hagrid/point:400`).
    `tools\train_more_data.bat` = build + compare + select.
  - LOPO cnn results (live score at the tau floor; current 12 Dec model `_jester_mix400` = 0.266):
    `_jester_hagrid` (all HaGRID classes at 1500) 0.189: point +13 and peace +12 recall points, but fist -24,
    loop -21 and more none read as point. The same recipe with seed 1 scored 0.154: with 3 people, seed luck
    (±0.1) is as big as any recipe difference, so LOPO cannot rank recipes any more.
- **Stranger test (16 Dec, `learning/stranger_eval.py`).** Replays people the models never trained on (IPN
  test people + Jester validation people: point, swipes, wave, none) through the live recogniser. `--pick-tau`
  chooses tau on half of the people (`person_of`/`half_of`, IPN people from the file name) and reports on the
  other half. Findings:
  - The 12 Dec model on IPN: recall 5%, wrong 9%, false fire 15% (score -0.43). Gestures are NOT reliable for
    strangers yet; voice, point-and-hold and pinch stay the dependable path.
  - IPN people point with a MOVING finger (fingertip travels a median 3.4 hand lengths, ours 0.06-1.8): the
    model read it as loop (162/300). Our loop = drawing a circle with the index finger; Jester's "Turning
    Hand" is rotating the whole hand, so it is no longer used as loop.
  - Biggest error: a relaxed, half-curled hand reads as fist (none -> fist 105-131 of ~740; point -> fist 44).
    Fist = reset (technician only): a gesture-only refused technician command is now silent (no toast, no
    face check, `runtime._decide`); spoken "reset" still explains.
  - Seed luck on strangers too: the same recipe scored -0.43 (seed 0) and -0.82 (seed 1).
- **Answers (16 Dec):** `augment.py` adds finger-length jitter, foreshortening and, for pose gestures (point,
  peace, fist, pinch_drag), a drifting never-circular hand path (`wander_path`); `train --aug-basic` = old
  augmentation (ablation). `learning/ensemble.py` averages several trained models' calibrated probabilities
  into one ONNX named `ensemble` (the runtime prefers it). An ensemble of 4 old models: -0.21 vs -0.30 for the
  12 Dec model on the same people. Batch 3 (`tools/train_stranger.sh`, log `tools/train_stranger_log.txt`):
  5 seeds x 2 recipes with IPN training people + a 2-seed control with the old augmentation, then ensembles.
- **Strangers at ~90 (17 Dec).** Measured as Varun asked: recall (gestures caught), precision (right gesture
  when one fires) and ignored (share of non-gesture clips on which nothing fires), on IPN test + Jester val
  people; tau / per-gesture tau / frames-in-a-row chosen on the cal half, reported once on the other half.
  - Nearly all remaining errors were IPN people's resting hands read as FIST (108 of 217 non-gesture windows;
    Jester people were already at 94% ignored). Those hands sat at the bottom edge of the picture (wrist y
    median 0.87; deliberate fists: ours 0.68 / p90 0.80, HaGRID 0.70 / p90 0.79). `recognizer.WRIST_MAX_Y`
    {"fist": 0.84}: a fist counts only with the wrist above 0.84 of the image height (keeps 96.5% of our own
    fists; set from the deliberate fists, the cal half had no resting fists to tune it on). r1_ens report
    half: ignored 0.750 -> 0.835, precision 0.935 -> 0.950, recall unchanged. A "fist must be still" rule was
    checked and rejected (wrist travel overlaps too much).
  - Batch 4 (`tools/train_stranger4.sh`): all IPN training windows (`clips_ipn_big`: point 1,932, none 975),
    HaGRID none 1,500 (hard negatives) + point / peace / fist 400, 6 seeds -> `r4_ens`. Report half:
    **recall 0.854, precision 0.963, ignored 0.879** (fist 0.95, wave 0.91, point 0.82, swipe_down 0.81,
    swipe_left 0.79) at tau 0.85, fist 0.99, 2 frames in a row. r124_ens (16 models): 0.859 / 0.948 / 0.818;
    r1_ens: 0.865 / 0.947 / 0.806. The 12 Dec model on the same people: recall ~0.36.
  - **Live since 17 Dec:** `models/gesture/active.json` -> `ensemble` (= r4_ens; `ensemble.json` carries
    tau 0.85, `tau_class` {"fist": 0.99}, `confirm_frames` 2, read by `GestureRecognizer`). CPU cost 2.8 ms per window (6 models in one ONNX, measured with the app running). Gesture work frozen 17 Dec (Varun: "wrap it up"): no more training batches; only the nightly self-learning may replace it, and only if it scores better on strangers. Old model files
    stay beside it; backup `models/gesture_backup_16dec`. Intent gate retrained on it (threshold 0.500;
    held-out people: false activations 0-1.1%, deliberate kept 96.9-99.5%); backup `models/intent_backup_16dec`.
  - Batch 5 (`tools/train_stranger5.sh`, 17 Dec): the same recipe on GRU, Transformer and ST-GCN, mixed with the cnn
    seeds. Report half: r4mix_ens (9 models) 0.856 / 0.946 / 0.827, r4mix5_ens (5) 0.851 / 0.938 / 0.822: same recall,
    more false fires than r4_ens (they reached 0.89 on the cal half: tuned there, did not carry over). r4_ens stays.
  - Local brain: qwen3.5:9b checked against 4b on the speech bench: hybrid 97.1% / 1.0% dangerous / p90 2.0 s vs
    4b 99.0% / 0% / 1.5 s. Stays qwen3.5:4b.
- Learned intent gate active since the 13 Dec `train_all` (threshold 0.902; retrained 17 Dec, see above): real
  gestures fire at >= 0.98 confidence and pass (p 0.93-0.95); unit tests pin the rule gate (`tests/test_runtime.make_rt`).

### Bugs found and fixed during the build (don't reintroduce)
- (10 Dec) Every WebSocket message with a NaN (hand-speed features of a voice-only command) was invalid JSON:
  the browser dropped it, so voice-only decisions never reached the equation panel. `server/app.py: dumps`
  now writes NaN/inf as null.
- (10 Dec) A quiet voice near the fixed -50 dBFS speech threshold dipped below it between words, so every
  sentence was cut into fragments (9 Dec log: "the there", "three tighten together", Vosk always empty).
  Fix: hysteresis in `UtteranceSegmenter` (keep speech 5 dB below the start threshold), floor lowered to
  -56 dBFS, and automatic gain per utterance (`audio.normalise_level`, max +24 dB) before Whisper and Vosk.
- (10 Dec) "Nova, what should I do next" would have run next_step (the name hid the wh-word). Fixed by
  `strip_call`.
- (front end, 10 Dec) A part hidden behind another in the 3-D view (`visible: false` in `targets`) could not be
  NAMED: "inspect fan blade 7" answered "which part?" when the camera faced the other side. Fix: every known part
  is a valid voice target (engine + LLM prompt); `visible` only limits pointing and gaze.
- (front end) Bloom/N8AO turned the whole frame black: `anisotropy` on materials without tangents makes NaN pixels
  that the blur spreads. Never use `anisotropy` in `web/src/scene/materials.ts`.
- (front end) The production CSS minifier kept only `-webkit-backdrop-filter` (Chrome ignores it): write only the
  unprefixed `backdrop-filter`; the build adds prefixes.
- Voice named part A while hand pointed at part B → voice silently won. Fix: cross-modal conflict check.
- "mark this" + pointing between two blades → ignored (silent voice diluted scores). Fix: consensus for
  silent inputs + clarify-before-ignore.
- ONNX export left model in train mode (dropout on afterwards). Fix above.
- Jester detection judged over whole video → 75% of good clips dropped. Fix: judge inside the chosen window.
- `Pool.imap` read the 23 GB archive ahead into RAM. Fix: bounded semaphore backpressure.
- HaGRID zip contains `.ipynb_checkpoints` duplicates. Fix: excluded in the loader.
- `learning/dataset.py` imported torch at module level (runtime doesn't need torch). Fix: lazy import.
- Calibration check-phase bookkeeping was convoluted. Rewritten.
- (live run) On battery the CPU sits at base clock: perception 7-8 fps, LLM cold load > 120 s. Not a code
  bug: pre-flight now shows a `power` item (warn on battery, re-checked every 15 s). Demo must be plugged in.
- (live run) One failed LLM warm-up disabled the LLM for the whole session. Fix: background retry every
  10 s (`speech/service.py: _llm_retry`) + `run_server.bat` pre-loads the model before the server starts.
- (live run) Whisper hallucinated "you", "uh", "the there ..." from room noise. Fix:
  `speech/asr.py: hallucination_reason` (word confidence < 0.35, filler words < 0.6, repetition loops);
  dropped ones fall back to Vosk and are logged in the `asr` event (`dropped`, `whisper_conf`) for tuning.
- (live run) The LLM labelled plain commands intent=confirm, so nothing happened. Fix: confirm/cancel/choice
  only exist in the schema while a question is pending, and the merge ignores them otherwise.
- (live run) "third probe" picked probe 2; keyword parser ignored ordinals. Fix: ordinals count as part
  numbers in `KeywordParser.targets` + prompt hint.
- (live run) "mark THAT crack on the seventh blade" → LLM said pointed → "which part?". Fix: a part named
  in the words beats the LLM's "pointed".
- "remove that one" was read as part number 1 (blade 1). Fix: "one" after this/that/the/an ordinal is a pronoun.
- Jester pre-training ~0% val accuracy: class weights + label smoothing pushed absent classes. Fix: absent
  classes weight 0 (`dataset.class_weights`).
- Trained on whole 1.2-2.0 s clips, run on 1.0 s windows: 98% whole-clip → 69% live replay (swipes 0%).
  Fix: live-length crops in training + models scored and chosen by live replay.
- Personal prototypes are embeddings of one model; after retraining they'd silently be wrong. Fix: rebuilt
  automatically when the model file is newer (`runtime._protos_stale`).

### NOT done yet (in priority order; see section 7 for how)
1. ~~Re-run tests + benchmark~~ done 9 Dec.
2. ~~First live run~~ done 9 Dec (see above). Still to try with a person at the camera: Face ID enrolment +
   liveness, gaze calibration, spoken (not typed) commands and their latency, canned gestures.
3. ~~Pre-training on HaGRID then Jester~~ done 9 Dec (`models/pretrained/<m>_{hagrid,jester}.pt`).
4. ~~Front end~~ built 10 Dec (`web/`, see section 8 for the spec it follows). Start screen, Face ID +
   liveness, gaze calibration (exact pursuit port), new-face sheet + one-minute gesture tutorial with animated
   hand demos, volunteer recording screen, test canvas, main HUD (manual left, tool crib + equation + camera
   right, Nova voice ribbon + captions + TTS bottom, pending sheets, AR callouts, hand cursor + gaze reticle,
   explode / X-ray dock). Build: `cd web && npm run build` (FastAPI serves `web/dist`, restart it once after the
   first build). Still to do: Varun's new equation; live test with speech + Face ID + calibration on a person.
5. Recording sessions with volunteers (≥ 3 people, 5–6 better): `tools\record_gestures.bat` until the UI
   exists. Gaurav done (270 good clips, 9 Dec); still missing his right-hand "none" sessions, and p02, p03...
6. Training: `tools\train_all.bat` (ablation + live replay scoring + automatic pick → `active.json` → intent gate).
   Until then an **interim model** is active (9 Dec, `learning/train_interim.py`, Gaurav only, takes split
   60/20/20, Jester-pretrained + 1200 Jester clips): on his held-out takes, replayed live: cnn recall 97.4%,
   wrong 2.6%, false fire 0% (gru/transformer 94.7%, stgcn 92.1%). SAME person, not a stranger result.
   tau ended at the search floor (0.30) because the few "none" calibration windows never fired: record more
   "none" sessions (right hand too) before trusting its false-fire rate.
7. Conflict trials per participant → `train_weights`.
8. ~~Evaluation scripts~~ written 9 Dec (section 7.8); they need trial and none-activity data to give results.
9. Fill the report with results (`docs/final_report_updates.md`), rehearse, freeze on 11 Dec.
10. ~~Optional: ensemble~~ done 16-17 Dec (`learning/ensemble.py`; live model = 6-seed cnn ensemble, section 6).
11. Housekeeping: `PROJECT_STATUS.md` is from before the backend (historical); this file supersedes it.

---

## 7. How to do each remaining task

**7.1 Tests.** `.venv\Scripts\python -m pytest -q tests` (or `run_tests.bat` → `test_log.txt`, also runs
`canvas_app.learning.benchmark`). Don't run with heavy jobs in parallel.

**7.2 Live run.** `.venv\Scripts\python -m canvas_app.server.app` (or `run_server.bat`; flags `--no-llm`,
`--no-speech`, `--no-whisper`, `--no-faceid`, `--whisper-model distil-large-v3`, `--gesture-model cnn`).
Open http://127.0.0.1:8765 (placeholder page shows preflight + video until `web/dist` exists).
Check: every preflight item ok; perception fps ≥ 25 (`/api/state` → fps); Whisper on cuda; end-of-speech →
understood latency (transcript events `latency_ms`; target < 1.5 s with LLM, < 600 ms keyword path);
LLM picks qwen3.5:4b; SNR reading sensible; Face ID enrolment + liveness; typed command via WS `text`.
Watch `server_log.txt` and `logs/session_*.jsonl`. Lighting: the earlier check failed in a dark room
(camera dropped to 15.6 fps): the demo needs a well-lit face. **Plug the laptop in**: on battery perception
drops to ~8 fps (pre-flight `power` item warns).

**7.3 Pre-training.** `tools\pretrain.bat` (logs `tools\pretrain_log.txt`): `pretrain_hagrid --ann
data\hagrid\annotations --model all` → `models/pretrained/<m>_hagrid.pt`; then `pretrain_jester --model all`
→ `<m>_jester.pt` + `jester_pretrain.json` (Jester val accuracy per class). GPU. First real HaGRID run: watch memory.

**7.4 Recording protocol** (per participant, ~20 min): consent (only landmarks are stored, not video);
optional Face ID enrolment; for EACH of the 8 gestures and EACH hand: ~15 takes (minimum 10), each a fixed
window (`recording/recorder.py: WINDOW_S`: point 1.4 s, pinch_drag 1.8, swipe_down 1.2, peace 1.4, loop 1.8,
swipe_left 1.2, fist 1.6, wave 2.0) after an animated demo + countdown; plus 2–3 "none" sessions of 30 s
(move naturally: reach, scratch, talk with hands, type), auto-sliced into 1.2 s windows (0.6 s stride).
Vary distance, lighting and posture across takes. Takes with > 30% missing hand frames are rejected with a message.
Instructions text: `recording/recorder.py: INSTRUCTIONS`. Counts: `GET /api/record/info`.
User id for clips = the enrolled profile id (or pass `user` in the request).

**7.5 Training.** `tools\train_all.bat` (logs `tools\train_log.txt`, several hours: ask Varun first).
Needs ≥ 3 participants. Training uses each recording whole AND cut into 1.0 s live-length windows
(`dataset.window_crops`): the live recogniser only sees the last 1.0 s, and training on whole clips only
measured 69% recognition in replay vs 98% whole-clip (swipes 0%). LOPO ablation for all 4 models with tags
`_scratch`, `_jester`, `_jester_mix400`, `_jester_mix` (Jester cap 1500/class) (11 Dec: `_hagrid`,
`_jester_mix100`, `_jester_mix400_nocrops` are commented out in the .bat to save hours). With < 4 people,
validation is 20% of the training people's takes (see section 6, 11 Dec). Each fold is also scored by replaying every held-out take frame by frame through the
real `GestureRecognizer` (`learning/live_eval.py`: live_recall / live_wrong / live_miss / live_false_fire /
live_score = recall − 2·wrong − 2·false fire) and again after a 2-take quick setup (`personal_*`).
Then `learning/select_best.py --final` ranks by live_score, trains the winner on everyone, writes
`models/gesture/active.json` (+ `results/gesture/best.json`), then the intent gate uses the active model.
Report: whole-clip and live metrics, per class, latency.

**7.6 Personal gesture prototypes / quick setup.** Strangers need no setup (base model, LOPO-tested). Optional
one-minute setup: Face ID, then `GET /api/setup/plan?hand=right` (8 gestures × 2 takes, one hand), each take via
`POST /api/record/start`; the `take` event carries `feedback` {recognized, match, message} from the live
recogniser; then `POST /api/gestures/enroll` (returns `pending` if no model yet; prototypes are built at
sign-in once a model exists). Prototypes = embeddings of whole takes + their 1.0 s windows; they are
rebuilt automatically when the model is newer than them or the user has new takes (`runtime._protos_stale`).
Console stand-in until the front end: `tools\quick_setup.bat` (after `tools\faceid_enroll.bat`).
New face: `StrangerWatch` (`security/onboarding.py`) emits one `new_face` event when an unknown face is in
view for 3 s (never twice for the same face per session; not during enrol/calibration/recording/liveness).

**7.7 Conflict trials.** UI test mode → `POST /api/trials/start` with e.g.
`{"participant":"P01","conditions":["voice_named","point_deictic","gesture_only","conflict","gaze_deictic"],
"spacings":[0.26,0.15,0.09],"noise":["quiet","noise_high"],"reps":3}` (~15 min). Pink noise plays from
the speakers (levels in dBFS; the measured SNR is logged per trial: that is the honest noise measure).
Then `.venv\Scripts\python -m canvas_app.learning.train_weights` (saves only if better on held-out people;
otherwise report that the rule weights held up, which is a valid result).

**7.8 Evaluation scripts (written 9 Dec; tests in `tests/test_evaluation.py`).**
- `python -m canvas_app.evaluation.trials_eval [--participant P01]`: reads the `trials` table (else
  `data/trials/*/trials.jsonl`), re-decides every trial offline from the logged evidence as: proposed (as run),
  fixed_weights, no_conflict_check, no_friction, speech_over_gesture. Correct / clarified / wrong / missed by
  condition × spacing × noise, latency, SNR, conflict asked-vs-silently-wrong, and `replay_agreement` (offline
  re-decision vs live; trust the baselines only if it is high, since only each input's top-3 parts are logged).
  Output `results/trials/` (json, 2 csv, 2 png).
- `python -m canvas_app.evaluation.false_activations [--session id] [--minutes N]`: every decision of a session
  re-decided with no gate / rule gate / learned gate; executed + confirm per minute. Output `results/false_activations/`.
- `python -m canvas_app.evaluation.speech_bench [--models ...]`: speech understanding accuracy and latency.

Original plan, kept for reference:
- From `data/trials/*/trials.jsonl`: command success rate, wrong-target rate, clarification rate,
  latency (median/p90), split by condition × spacing × noise; conflict trials: clarify vs silent-wrong.
- Baselines by offline re-scoring of the logged per-input probabilities (each decision logs the top
  candidates with per-input p, friction, weights): (a) fixed speech-over-gesture rule (voice command; voice
  part if named, else the pointed part; gesture only if no speech), (b) fixed weights without quality
  scaling, (c) learned weights. Same trials, same ground truth.
- False activations per minute: run the system (test mode, G_toggle on) while a participant does the
  "none" activities for N minutes; count executed/confirm decisions; compare rule gate vs learned gate
  (offline from logged intent features) vs no gate.
- Gesture models: LOPO tables from `results/gesture/`, CPU latency from `learning/benchmark.py`.
Output CSV + matplotlib figures into `results/` for the report.

**7.9 Rehearsal / freeze (11 Dec).** Full run-through with a stranger; checklist: laptop plugged in, sleep
off, good light, Ollama running, preflight all green, mic level, `--no-llm` fallback ready, typed-command
box as backup, reset work order between runs (`POST /api/workorder/reset`). No new features after freeze.

---

## 8. Front-end spec (to build in `web/`)

**Stack:** Vite + React 19 + TypeScript, React Three Fiber v9 + drei, three.js (WebGPURenderer, which falls
back to WebGL2; if anything is unstable, use WebGLRenderer: reliability wins), Motion (motion.dev) for
spring animations. `npm run build` → `web/dist`, which FastAPI serves at `/` automatically. Dev: Vite proxy
`/ws`, `/api`, `/video.mjpg` → `http://127.0.0.1:8765`.

**Look:** iOS-style "liquid glass": translucent blurred panels (backdrop-filter), soft depth, spring
motion, a Dynamic-Island-style status pill at the top (listening / transcript / decision / toasts).
No Apple logos, icons or fonts (use Inter or Geist + original/Lucide icons). Dark industrial theme.

**Screens / parts:**
1. **Preflight / start**: statuses from `hello.preflight` + `preflight` events (camera, hands, face,
   gesture_model, canned_gestures, face_id, speech/whisper/vosk/llm, microphone, engine, weights). Buttons:
   Face ID sign-in, Continue as guest (`POST /api/user/guest`), Calibrate gaze, Record gestures, Test mode.
2. **Face ID setup** (iPhone-like): name + role → `POST /api/faceid/enroll`; ring of 5 pose sectors filling
   from `enroll` events (`progress` per pose, `hint`); then liveness prompts from `liveness` events
   (blink / turn); success animation. Show who is signed in (`state.user`: name, role, verified, live).
3. **Gaze calibration**: full-screen; `POST /api/calibrate/start`; wait 1.0 s; animate a dot along
   `pursuit_dot(t)` (exact port) for 14 s; then the 5 check dots; show result from `calibration` events
   (`check_error`, `quality` good/ok/poor) with a retry button.
4. **Gesture recording**: per gesture an animated hand demonstrating it (draw a 21-point skeleton
   animation; keyframes can be generated from a good recorded take's `preview`), choose hand, countdown,
   `POST /api/record/start {label, hand}`, progress bar for the window, then the `take` event: replay
   `preview`, ok/retry message, "delete last" (`POST /api/record/delete_last`), per-class counts
   (`GET /api/record/info`). "None" session: 30 s with suggested activities. (Volunteer data collection;
   reached from the start screen, not shown to judges.)
4b. **New-user onboarding** (what a judge sees; must feel like setting up a phone, never like data collection):
   on `new_face` show a glass sheet "New here? Set up in about a minute" with **Set up** / **Continue as
   guest** (guest is one tap and always works; the sheet never reappears for that face). Set up = Face ID
   (screen 2, name only, role technician) → gesture tutorial from `GET /api/setup/plan`: per gesture a looping
   animated hand + one-line instruction, auto countdown (no buttons), 2 takes, then the take's
   `feedback.message` as a friendly toast (a misread take still counts; never "error"/"failed"); progress dots
   for the 8 gestures; skip button per gesture and for the whole tutorial; finish → `POST /api/gestures/enroll`
   → "You're all set" with the user's name. Total ≈ 70 s gestures + ≈ 20 s Face ID.
5. **Main AR scene**: procedural TF-1 turbofan in 3-D (nacelle, spinner, fan case, 18 fan blades, 12 case
   bolts, booster, 3 HPC stages, combustor, HPT, LPT, exhaust cone, 4 EGT probes, 2 vibration sensors,
   6 harness connectors). One mesh/group per part id from `hello.catalog.parts` (use `layout.angle` and
   `layout.z` as placement hints). Status colours from `workorder.status` (faulty / removed / replaced /
   signed_off ...). Exploded view (`workorder.exploded`), X-ray toggle, hover/selection glow on
   `workorder.selected`, pointer cursor and gaze reticle (`state.hands[].cursor`, `state.gaze` with
   `gaze_sigma` as reticle size). **Every ~66 ms send `{"type":"targets","items":[{id,x,y,r,visible}]}`**:
   each part's projected screen position as 0..1 fractions of the window and an on-screen radius. Without
   this, pointing and gaze cannot select parts.
6. **Panels:** work order (faults, current step, spec, warnings from `current_step`), part card for the
   selected part (part number, status, live sensor value vs limit from `workorder.sensors`), notes,
   sign-offs, audit trail (`history`), report button (`/api/report.html`, print → PDF).
7. **Equation panel (top-right):** from each `decision` event, animate G_toggle, I_intent (+ reason),
   per-input weights w_k, P_k for the best and runner-up, λF, scores, margin/lead, and the outcome
   (execute / confirm / clarify / ignore + reason). This is the research made visible.
8. **Webcam PiP (bottom-right):** `<img src="/video.mjpg">` with the skeleton overlay; click to enlarge.
9. **Questions:** `pending` events → confirm sheet (Yes/No, also voice "yes"/thumbs up) or clarify sheet
   (two options; voice "the first one", or naming the part), with countdown (`expires_in`). Send
   `{"type":"resolve","action":"confirm"|"cancel"|"choose","index":n}` for taps.
10. **Fallbacks:** typed command box → `{"type":"text","text":...}`; touch commands → `{"type":"command",...}`;
    on/off toggle → `{"type":"toggle","on":bool}`.
11. **Test canvas** (test mode): full-screen; render `trial` events: targets (x, y, r as window fractions),
    goal in green, instruction text, progress; result flash; `trials` finished → summary.

**Spoken feedback warning:** if the UI speaks (speechSynthesis), the mic will hear it and Whisper will
transcribe the system's own voice. Either don't use TTS, or add a backend endpoint to pause speech
processing while TTS plays (not implemented yet).

---

## 9. Timeline to the demo

| Day | Plan |
|---|---|
| Tue 9 Dec | Re-run tests; live run + fixes; start pre-training (unattended); build the front end |
| Wed 10 Dec | Record volunteers; train (train_all); conflict trials; evaluation scripts; front-end polish |
| Thu 11 Dec | Results into the report; rehearsal with a stranger; fixes only; **freeze** |
| Fri 12 Dec | Demo |

---

## 10. History of decisions (why things are the way they are)

- Jet engine chosen over an F1 car (better fit for "real industrial use"); fictional TF-1, no branding.
- Both hands supported (the original synopsis said right only, which was a mistake).
- MediaPipe upgraded to 1.3 (Tasks API); latest tools preferred throughout.
- 4 gesture models compared (1D-CNN, GRU+attention, small Transformer, ST-GCN), all < 200k params, ONNX < 2 ms CPU.
- Few volunteers → pre-training (HaGRIDv2 shapes + Jester motion), augmentation (no mirroring),
  per-user prototype enrolment, MediaPipe canned-gesture vote for strangers.
- Speech: LLM at the centre (users shouldn't learn fixed words) with Whisper; Vosk kept as fallback and
  baseline. The equation is unchanged; voice evidence is factored P(cmd)·P(part|cmd).
- Gaze calibration changed from 3 static points to smooth pursuit (more data, measures lag, less tedious).
- Face ID-style security: operator-only sign-off/reset, guest mode for judges, liveness (blink + turn).
- Downloads were done through `.bat` files because the previous assistant had no terminal on the laptop.
  In Claude Code you can run commands directly, but keep the `.bat` files: Varun uses them by double-click.
