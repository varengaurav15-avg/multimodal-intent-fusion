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
Score(i) = G_toggle · I_intent · [ Σ_k w_k · P_k(i)  −  λ · F(i) ]      k ∈ {voice, gesture, gaze}
P_k(i)   = P_k(command) × P_k(part | command)          i = (command, part) candidate
```
- **G_toggle** ∈ {0,1}: engagement switch, toggled by a wave (open palm side to side near the face);
  calling the assistant ("Hey Nova") or tapping its orb also switches it on.
- **I_intent** ∈ {0,1}: intent gate: deliberate vs incidental movement (rules now; learned model optional).
- **w_k**: per-input trust = base weight (voice .5, gesture .3, gaze .2) × current quality, renormalised.
  Optional learned weight network replaces it only if it wins on held-out people.
- **F(i)** = 1 − exp(−Σ_j exp(−d²/2s²)), s = 2.5·max(r): crowding friction; λ = 0.10.
- Margin check: best must lead runner-up by 0.10, else clarify.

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
  swipe_down→remove, peace→mark, loop→inspect, swipe_left→undo, fist→reset, pinch_drag→explode.
  point = target only; wave = toggle; thumbs up/down (MediaPipe canned) = yes/no.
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
clarify ("inputs disagree") · top two within margin and together ≥ min_score → clarify · best < 0.20 → ignore ·
operator-only and not verified → ignore (runtime shows why and starts liveness) · destructive, or
confirm-if-gesture-only without a spoken command → confirm · else execute.
**Silent inputs defer:** an input with no opinion on the command or the part uses the weighted consensus
of the others (not uniform), so "mark *this*" + pointing isn't penalised.
**Plausible candidates:** only commands/parts ≥ 15% of some input's best (max 3 commands × 5 parts), so 53
parts don't dilute the margin.

**Speech** (speech/service.py): energy VAD (noise floor + 9 dB, 300 ms pre-roll, 450 ms hangover, 12 s max)
→ Whisper large-v3-turbo (cuda float16, beam 1, word timestamps, hotwords = scene vocabulary; falls back to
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

Tests: 130 total, all pass (10 Dec evening, after the camera / wake word / orb work). Benchmark BENCH_EXIT=0 (ONNX CPU ms: cnn 0.20, gru 0.30,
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
10. Optional: ensemble of the 4 gesture models (runtime looks for a model named "ensemble"; not implemented).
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
`_scratch`, `_hagrid`, `_jester`, `_jester_mix` (Jester cap 1500/class), `_jester_mix400`, `_jester_mix100`,
`_jester_mix400_nocrops`. Each fold is also scored by replaying every held-out take frame by frame through the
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
