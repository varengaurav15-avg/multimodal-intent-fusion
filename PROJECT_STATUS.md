# PROJECT_STATUS.md
<!-- Last updated: 2026-11-27 · Do not commit without owner review -->
<!-- 2026-12-07 (Varun's copy): upgraded to MediaPipe 1.3.0 Tasks API (Hand + Face Landmarker), NumPy 2, OpenCV 5.1,
ONNX Runtime 1.32; added per-user gaze calibration (perception/gaze.py, calibrate_gaze.py); added canvas_app/learning/
(4 gesture models: cnn, gru, transformer, stgcn; LOPO training with temperature scaling and FAR-based threshold;
HaGRIDv2 landmark pretraining; ONNX live recogniser); tests/ (pytest). Report text: docs/final_report_updates.md -->
<!-- 2026-12-03 (Varun's copy): switched hand tracking from right-hand-only to both hands. Other sections still describe 27 Nov state. -->

> [!IMPORTANT]
> This file is the single authoritative project-continuity record.
> Every future AI coding session must read it before touching any code.
> Update it at the end of every work session before committing.

---

## 1. Project Identity

**Full title (from synopsis — authoritative):**
> Learned Multimodal Intent Resolution for a Live Digital Canvas: Gating Unintended Activations and Resolving Voice–Gesture Conflicts on a Commodity Webcam

**Short name used in code and docs:** Live Interactive Motion/Vision

**Repository:** `Pavankumar202/live-interactive-motion-vision`
**Local folder:** `~/Desktop/canvas-project`
**GitHub visibility:** Unverified — web search returned no public result on 2026-11-27. The remote URL is configured and local `main` is in sync with `origin/main`.

---

### 1a. Synopsis Requirements

> [!IMPORTANT]
> The items below are objectives stated in or directly implied by the synopsis.
> They are requirements, not implementation choices. Do not modify them to match
> current implementation shortcuts, and do not claim an item here unless it is
> verified against the synopsis.

The system must:

1. **Temporal gesture intent gating** — distinguish intentional gesture commands from incidental hand motion using a temporal model; include a non-command class that rejects unintended activations.
2. **Head-orientation and engagement cues** — use head-pose signals (head-yaw and head-pitch from face landmarks) as an **attention and engagement proxy** to determine whether the user is engaged with the system before accepting commands. This is **head-orientation estimation, not eye-gaze tracking**; no gaze estimation or pupil-tracking hardware is assumed.
3. **Offline speech recognition** — recognise a restricted spoken vocabulary without a network connection.
4. **Spoken confirmation for destructive actions** — require a spoken confirmation word before irreversible canvas operations execute.
5. **Voice–gesture–gaze conflict resolution** — when the modalities disagree, resolve the conflict by a principled mechanism rather than by fixed priority. The term "gaze" in this context refers to the **head-orientation proxy** described in item 2 above, not eye-gaze estimation.
6. **Learned adaptive modality weights** — the system must learn from interaction data how much to trust each modality in context, not use fixed hand-tuned weights.
7. **Spatial friction** — bias selection towards objects near the pointing target; account for the ambiguity zone around closely spaced objects.
8. **Clarification and abstention** — when the system cannot resolve intent with sufficient confidence, it must ask for clarification or abstain rather than guess.
9. **Commodity webcam constraint** — the full pipeline must run in real time on a standard laptop webcam; no depth sensor or GPU is assumed.
10. **Evaluation against baselines** — report specific metrics and compare against rule-based baselines (see §7).

> [!NOTE]
> Offline-only operation appears to be a project design decision (Vosk model chosen for
> offline use; no network calls in the planned architecture) rather than a verified
> verbatim requirement from the synopsis. It is recorded here as an architectural decision
> in §1b until confirmed against the synopsis text.

### 1b. Implementation Choices (current)

> [!NOTE]
> The items below are decisions made during implementation, not requirements from
> the synopsis. They can be changed without altering the project objectives.

| Choice | Current value | Rationale / notes |
|---|---|---|
| Supported hands | Both hands (changed 2026-12-03) | `vocabulary.py` has `HANDS = ("left", "right")`. `HandTracker` returns every tracked hand, dominant first; `config.dominant_hand` (default `"right"`) picks the cursor hand when both are visible. Gesture clips must record handedness. |
| Gesture shapes | 8 gesture classes + `none` (non-command) — **shape names frozen** in `vocabulary.py` on 2026-11-27 | Required by temporal recogniser; names must not change after data collection starts |
| Gesture-to-command mapping | See §1c — **frozen** in `vocabulary.py` on 2026-11-27 (owner-confirmed) | Confirmed by owner 2026-11-27; names and mappings must not change after data collection starts |
| Temporal window | 32 frames (~1 s), resampled | Chosen to capture motion duration; not mandated by synopsis |
| Classifier architecture | 1D-CNN over landmark sequences (planned) | One valid approach to temporal intent gating |
| Canvas commands | delete, move, color, create, undo, clear | Chosen command set for the prototype canvas |
| Resolution | 640 × 480 | Default webcam setting; not mandated |
| Speech model | Vosk `vosk-model-small-en-us-0.15` | Chosen offline model; American English |
| Offline operation | No cloud services; Vosk runs locally | Project design decision — see note in §1a |

### 1c. Gesture Vocabulary — Frozen Shapes and Mapping

**Gesture shape names and `none` class** — frozen in `vocabulary.py` on 2026-11-27. **`GESTURE_TO_COMMAND` mapping** — also frozen on 2026-11-27 (owner-confirmed). Do not change either after data collection starts; trained models depend on exact names, order, and command assignments.

| Index | Class | Hand shape | Motion | Role |
|---|---|---|---|---|
| 0 | `point` | Index out, others curled | Steady | Aims the pointing ray / selects target only |
| 1 | `pinch_drag` | Thumb + index pinched | Hold and move | — |
| 2 | `swipe_down` | Open hand, fingers together | Quick downward flick | — |
| 3 | `peace` | Index + middle out | Held steady | — |
| 4 | `loop` | Index out | Small circle in air | — |
| 5 | `swipe_left` | Open hand, fingers together | Quick leftward flick | — |
| 6 | `fist` | Closed fist | Held ~1 s | — |
| 7 | `wave` | Open palm near face | Side to side, twice | Engagement toggle only |
| 8 | `none` | Anything else | Anything | Non-command (hard negatives) |

**`GESTURE_TO_COMMAND` mapping** — as it currently stands in `vocabulary.py`:

```python
GESTURE_TO_COMMAND = {
    "pinch_drag": "move",       # frozen
    "swipe_down": "delete",     # frozen
    "peace":      "create",     # frozen
    "loop":       "color",      # frozen
    "swipe_left": "undo",       # frozen
    "fist":       "clear",      # frozen
}
# "point" supplies the target only.
# "wave" toggles engagement only.
```

> [!IMPORTANT]
> Both the gesture shape names and the `GESTURE_TO_COMMAND` command mapping are **frozen as of 2026-11-27** (owner-confirmed). Neither the shape names nor the command assignments may be changed without explicit owner approval. Do not alter them after data collection starts.

**Voice vocabulary** — also in `vocabulary.py`:
Command words: `delete, move, color, create, undo, clear`.
Synonyms: `remove→delete`, `make/add→create`, `paint→color`.
Confirmation always required for `clear`; also required for gesture-only `delete`.

### 1d. Proposed Data Collection Targets

> [!NOTE]
> The quantities below are **proposed targets**, not verified synopsis requirements.
> They are stated as goals, not guarantees.

- ≈ 25 clips per gesture class per participant.
- ≈ 10 minutes of non-command movement per participant.
- Participants held out entirely for the test split; no recordings from test participants may appear in training or validation.

---

## 2. Environment

### Verified — macOS (development machine)

| Item | Verified value |
|---|---|
| OS | macOS 27.0.1, Apple Silicon (arm64) |
| Python | 3.11.18 (Clang 21.0.0) — from `.venv` |
| numpy | 1.26.4 |
| opencv-contrib-python | 4.10.0 |
| mediapipe | 0.10.14 |
| torch | 2.15.0 |
| vosk | 0.3.44 (installed; `vosk.VERSION` attribute absent in this build) |
| sounddevice | 0.5.6 |
| Camera backend | `cv2.CAP_AVFOUNDATION` (macOS) |
| Vosk model | `models/vosk-model-small-en-us-0.15/` present on disk (excluded from Git) |
| Virtual environment | `.venv/` (Python 3.11, excluded from Git) |

> [!NOTE]
> `scikit-learn`, `pandas`, and `matplotlib` are listed in `requirements.txt` and appear
> in `.venv/lib/` but were not individually version-verified.
> `matplotlib` cache directory at `~/.matplotlib` is non-writable; builds to a temp dir
> each run (startup noise only, no functional impact).

### Unverified — Windows 10/11

> [!WARNING]
> Windows compatibility has **not been tested**. The code uses `cv2.CAP_DSHOW` on Windows
> (branch in `camera.py`), `sounddevice` (which ships PortAudio and avoids PyAudio), and
> `mediapipe 0.10.14` which the `requirements.txt` comment notes should work on Windows 10/11.
> No Windows run, `check_env.py` output, or CI result exists in the repository.

### `requirements.txt` compatibility note (verbatim from file comment)

> Works on Windows 10/11 and macOS (Intel + Apple Silicon). Python 3.10–3.12 (3.11 recommended).
> numpy is pinned below 2 because mediapipe 0.10.14 is built against numpy 1.x.

---

## 3. Project Roadmap

| Phase | Title | Scope | Status |
|---|---|---|---|
| **Phase 0** | Environment and project setup | Repo, structure, vocab, env check, requirements | ✅ Complete — commit `15a7f12` |
| **Phase 1** | Perception foundation | Webcam capture, hand tracking, cursor; **face landmarks and head-orientation estimation; offline speech input** | 🔄 Partial — hand tracking done, head orientation and speech not started |
| **Phase 2** | Live digital canvas | Shape model, renderer, command execution | ⬜ Not started |
| **Phase 3** | Gesture dataset collection | Recording script, labelled clip storage | ⬜ Not started |
| **Phase 4** | Learned intent gating | Temporal model, non-command class, engagement gate | ⬜ Not started |
| **Phase 5** | Voice input and spoken confirmation | Vosk integration, confirmation protocol | ⬜ Not started |
| **Phase 6** | Multimodal conflict resolution | Adaptive weights, spatial friction, clarification/abstention | ⬜ Not started |
| **Phase 7** | Evaluation | Baselines, metrics, report | ⬜ Not started |

---

## 4. Progress Detail

### Phase 0 — Complete (commit `15a7f12`)

| Step | Description |
|---|---|
| 1 | Repository created, `.gitignore` committed |
| 2 | Project folder structure created (`setup_structure.py`) |
| 3 | `vocabulary.py` authored and committed — gesture shape names and voice vocabulary frozen 2026-11-27 |
| 4 | `check_env.py` and `camera_test.py` authored and committed |
| 5 | `gestures.md` authored and committed |
| 6 | `requirements.txt` committed |

### Phase 1 — Partial (hand tracking untracked; head orientation and speech not started)

| Step | Component | Description | Status |
|---|---|---|---|
| 1 | Camera | `camera.py` — cross-platform webcam helper with threaded mode | ✅ Written |
| 2 | Packets | `packet.py` — data-transfer dataclasses | ✅ Written |
| 3 | Config | `config.py` — centralised `TrackingConfig` dataclass | ✅ Written |
| 4 | Hand tracking | `hands.py` — `HandTracker`, `CursorMapper`, One Euro filter, pointing ray | ✅ Written |
| 5 | Demo | `demo_cursor.py` — two-panel demo with performance instrumentation | ✅ Written |
| 6 | Optimisation | `model_complexity=0`, `process_scale=0.60`, threaded camera | ✅ Applied |
| 7 | Measurements | Skipped-frame counter and capture-to-tracking age in demo | ✅ Applied |
| 8 | Testing | Live performance run on macOS, all 4 tags | ✅ Completed 2026-11-27 (see §6) |
| 9 | Commit | Commit hand-tracking files | ⬜ Pending owner approval of this document |
| 10 | Head orientation | Face landmark detection and head-pose estimation module | ⬜ Not started |
| 11 | Speech input | Offline Vosk microphone capture and word event pipeline | ⬜ Not started |

---

## 5. Source Files

All paths relative to `~/Desktop/canvas-project/`.

### Committed (commit `15a7f12`)

| File | Responsibility |
|---|---|
| `canvas_app/common/vocabulary.py` | Gesture shape class list (8 + `none`) — shape names **frozen** 2026-11-27. `GESTURE_TO_COMMAND` mapping — also **frozen** 2026-11-27 (owner-confirmed): `pinch_drag→move`, `swipe_down→delete`, `peace→create`, `loop→color`, `swipe_left→undo`, `fist→clear`. Voice vocabulary, Vosk grammar list, `HAND = "right"` constant. |
| `check_env.py` | Phase 0 environment check: Python version, all imports, camera open, MediaPipe Hands + FaceMesh smoke test, frame-rate check, torch device, microphone 16 kHz recording, Vosk model folder presence. |
| `camera_test.py` | Minimal standalone webcam test using `cv2.CAP_AVFOUNDATION`. Not part of the app package. |
| `gestures.md` | Human-readable gesture reference. Must be kept in sync with `vocabulary.py`. |
| `requirements.txt` | Pinned dependency list with rationale comments. |
| `setup_structure.py` | One-shot script that creates all package folders and `__init__.py` stubs. |
| `.gitignore` | Excludes `.venv/`, `__pycache__/`, `*.pyc`, `.DS_Store`, `models/`, `data/`, `logs/`, `*.pt`, `*.pth`, `.env`. |

### Untracked — Phase 1 hand-tracking files (written, not yet committed)

| File | Responsibility |
|---|---|
| `canvas_app/common/camera.py` | Cross-platform webcam helper. Selects `CAP_DSHOW` (Windows), `CAP_AVFOUNDATION` (macOS), or default (Linux). Two modes: synchronous (blocking `read()`) and threaded (background thread keeps only the latest frame; older frames are discarded). Context-manager; mirrors frames; timestamps with `time.perf_counter()`. |
| `canvas_app/common/packet.py` | Data-transfer dataclasses: `PointingRay`, `HandState`, `WordEvent`, `FramePacket`. Image coordinates = normalised 0–1 over camera frame; canvas coordinates = normalised 0–1 over canvas. **`FramePacket.head_yaw` and `head_pitch`** are present as `Optional[float] = None` **placeholder fields** — no face/head-orientation module has been written yet, so they are always `None` at runtime. **`FramePacket.words`** is present as an empty `List[WordEvent]` **placeholder field** — no speech capture module has been written yet, so it is always `[]` at runtime. |
| `canvas_app/common/config.py` | Frozen `TrackingConfig` dataclass — single source for all tunable numbers. Active values: `model_complexity=0`, `max_hands=2`, `process_scale=0.60`, `camera_width=640`, `camera_height=480`, `camera_fps=30`, `threaded_camera=True`, `cv_threads=None`, `cursor_region=(0.2, 0.1, 0.8, 0.7)`, `cursor_min_cutoff=1.0`, `cursor_beta=0.05`. |
| `canvas_app/perception/hands.py` | `OneEuroFilter` (adaptive low-pass), `CursorMapper` (active-region clip + filter, reads defaults from `config.py`), `compute_pointing_ray` (index MCP → TIP direction in pixel space using original frame dimensions), `HandTracker` (MediaPipe Hands wrapper; reads all settings from `TrackingConfig`; tracks both hands with one cursor filter per hand; `process()` returns a list of `HandState`, dominant hand first; exposes `primary`, `timings`). |
| `canvas_app/demo_cursor.py` | Phase 1 demo and measurement entry point. Two-panel OpenCV window (camera left, canvas right). Per-30-frame performance log: `read`, `prep`, `mp`, `post`, `render`, `display` timings (ms), capture-to-tracking `age` (ms), skipped camera frame count, right-hand and rejected-left frame counts. Keys 1–4 tag the measurement scenario; `s` toggles cursor smoothing; `q` quits. |
| `place_files.py` | Scaffold utility only — not part of the application. Reads the `# PLACE: path/to/file.py` marker at the top of each `.py` file in the project root and moves it to the declared target path. |

### Empty stub packages (committed, no logic yet)

`canvas_app/canvas/`, `canvas_app/gating/`, `canvas_app/scoring/`,
`canvas_app/eventlog/`, `canvas_app/evaluation/` — each contains only `__init__.py`.

### Model asset (on disk, excluded from Git by `.gitignore`)

`models/vosk-model-small-en-us-0.15/` — Vosk small English model. Present on disk; verified by `check_env.py` logic.

---

## 6. Phase 1 Hand-Tracking Performance Results

> [!CAUTION]
> All results below are **informal measurements from a single interactive run on macOS**
> (Apple Silicon arm64, 2026-11-27). They are not controlled benchmarks. Values will vary
> with CPU load, scene complexity, and camera driver behaviour. No results have been saved
> to a log file. Do not cite these numbers in a formal evaluation.

### Test conditions

- Hardware: Apple Silicon Mac (arm64), built-in webcam, no external GPU.
- Resolution: 640 × 480, 30 fps target.
- Config: `model_complexity=0`, `max_hands=2`, `process_scale=0.60`, `threaded_camera=True`.
- Measurement window: 30 processed frames per printed line.
- Tags pressed interactively during the run (keys 1–4).

### Detection results — macOS only, 2026-11-27

| Tag | Scenario | FPS | Age (ms) | Skipped frames | Right-hand det. | Left rejected |
|---|---|---|---|---|---|---|
| `0-untagged` | Startup, before first tag | — | — | 2 (at startup) | — | — |
| `1-right-still` | Right hand, still | ≈ 29.6–30.4 | ≈ 10.8–14.2 | 0 (all tagged windows) | Initially 27/30, then sustained 30/30 | n/a |
| `2-right-fast` | Right hand, fast movement | ≈ 29.6–30.4 | ≈ 13.5–17.0 | 0 | Sustained 30/30 | n/a |
| `3-left-first-then-right` | Left hand enters first, right added later | ≈ 29.6–30.4 | ≈ 10.8–17.0 | 0 | Several windows at 0/30 while only left hand present; right hand reacquired after both visible — recovery time not guaranteed | Typically 25–30/30 during stable left-only windows; varied during transitions and after right-hand reacquisition |
| `4-left-only-then-removed` | Left hand only, then removed | ≈ 29.6–30.4 | ≈ 10.8–14.2 | 0 | Stable 0/30 (correct — no right hand present) | Stable 30/30 |

> [!NOTE]
> The 2 skipped frames in the `0-untagged` window occurred at startup before the main
> loop reached steady state. All tagged measurement windows reported 0 skipped frames.
>
> The initial 27/30 reading under `1-right-still` likely reflects the first measurement
> window beginning before the hand was fully in frame. Subsequent windows were 30/30.
>
> Tag `3` observed behaviour: when only the left hand was present, right-hand detection
> was 0/30 (correct). Left-hand rejection was typically 25–30/30 during stable left-only
> windows but varied during hand-entry transitions and after the right hand was reacquired.
> After the right hand entered the frame alongside the left, the right hand was reacquired
> within the observed run. No claim is made about MediaPipe's internal palm-detector
> scheduling; only the observed output counts are recorded here.

### Shutdown test — macOS

Clean shutdown confirmed on macOS via `q` key: `tracker.close()` and
`cv2.destroyAllWindows()` completed without error or warning.

### Component timing — macOS only, 2026-11-27 (measured by `demo_cursor.py`)

| Component | Measured range (ms) | What it covers |
|---|---|---|
| `read` | 5.2–9.1 | Time from loop start to `cam.read()` returning |
| `prep` | 0.9–1.05 | BGR → RGB conversion; optional resize to `process_scale` |
| `mp` | 9.6–13.7 | MediaPipe Hands inference (`model_complexity=0`) |
| `post` | 0–0.03 | Right-hand selection, pointing ray, cursor update |
| `render` | 0.41–0.56 | OpenCV drawing (skeleton, boxes, text) |
| `display` | 12.8–13.1 | `cv2.imshow` + `waitKey(1)` |
| `age` | 10.8–17.0 | From camera capture timestamp to tracking output complete (`t_track − timestamp`). This is **not** full end-to-end display latency; it does not include render or display time. |

> [!NOTE]
> `age` = `t_track − timestamp`, where `timestamp` is set inside `Camera._prepare_frame()`
> immediately after the frame is mirrored, and `t_track` is set immediately after
> `tracker.process()` returns. It measures the pipeline from capture to tracking output
> only. Full end-to-end latency to display would additionally include render and display time.

---

## 7. Planned Evaluation

> [!NOTE]
> This section records the planned evaluation design. No evaluation has been run yet.

### Metrics

- **False activations per minute** — commands triggered by incidental hand motion (non-command class failures).
- **Wrong-target rate** — commands executed on the wrong canvas object.
- **Command success rate** — percentage of intentional commands correctly executed end-to-end.
- **End-to-end latency** — elapsed time from intent onset (gesture/speech start) to canvas update.

### Planned baseline comparisons

**Stage 1 — Intent gating:**
- *Immediate execution*: every detected gesture triggers its command with no temporal gating.
- *Persistence / cooldown rules*: gesture must persist for N frames; then a cooldown period suppresses re-activation. Fixed thresholds, no learning.

**Stage 2 — Conflict resolution:**
- *Fixed speech-over-gesture priority*: when voice and gesture conflict, voice always wins, with no learned or context-sensitive weighting.

The learned system is compared against each baseline on the metrics above.

---

## 8. Optimization Decisions

> [!NOTE]
> These are implementation choices made to meet the real-time constraint on a commodity
> webcam. They are distinct from the synopsis requirements in §1a.

| Setting | Value | Rationale |
|---|---|---|
| `model_complexity` | `0` (Lite graph) | Selected MediaPipe setting. Achieved approximately 29–30 FPS in the informal macOS run. No controlled comparison against setting `1` has been performed. |
| `max_hands` | `2` | Observed that tracking both hands allows the right hand to be detected even when the left hand is also visible. With `max_hands=1`, the observed result was that a visible left hand could prevent right-hand detection (not a claim about MediaPipe internals). |
| `process_scale` | `0.60` | MediaPipe is fed a 60%-resolution copy. Landmarks are normalised, so pointing ray and cursor mapping are unaffected. Chosen empirically. The measured `mp` inference time at `process_scale=0.60` is recorded in §6; no controlled comparison against `process_scale=1.0` or other values has been performed, so no inference-time improvement is claimed. Similarly, no controlled comparison against `model_complexity=1` has been performed; the ≥ 29 FPS result at `model_complexity=0` stands alone. |
| `threaded_camera` | `True` | Background capture thread keeps the latest frame ready; the main loop always gets the freshest frame. Skipped frames (captured but not processed) are counted by `demo_cursor.py`. |
| One Euro filter `beta` | `0.05` | Tuned for smooth cursor at typical pointing speeds without excessive lag during fast movement. |

---

## 9. Known Issues

| # | Severity | Issue | Status |
|---|---|---|---|
| 1 | ~~Medium~~ | ~~`config.py` `max_hands=1` and `hands.py` `max_num_hands=2` are inconsistent.~~ | ✅ **Resolved** — `config.py` now has `max_hands=2`; `HandTracker` reads it from `TrackingConfig`. |
| 2 | ~~High~~ | ~~`demo_cursor.py` references `tracker.timings` and `tracker.rejected_hand` which do not exist in `HandTracker`.~~ | ✅ **Resolved** — both attributes are defined and populated in the current `hands.py`. |
| 3 | Low | `~/.matplotlib` non-writable; uses a temp cache dir every run. | Low priority — cosmetic startup noise only, no functional impact. |
| 4 | Info | Windows compatibility **untested**. Code paths exist (`CAP_DSHOW`, `sounddevice`) but no run has been performed. | Pending — see §2. |
| 5 | Low | `vosk` Python package does not expose a `VERSION` attribute; version inferred from `requirements.txt` (`0.3.44`). | Cosmetic. |
| 6 | Unverified | `camera.py` calls `self._cap.release()` before the background thread's second `join()`. On macOS/AVFoundation this was benign during testing. On Windows/DirectShow, the driver may behave differently if the thread is blocked in `cap.read()` at that moment. **This is an unverified cross-platform consideration, not a confirmed bug.** | Requires a Windows test to determine whether a fix is needed. |

---

## 10. Next Development Tasks

### Step 1 — Commit current Phase 1 hand-tracking files (after owner approval)

Commit should include exactly these untracked files:
- `canvas_app/common/camera.py`
- `canvas_app/common/config.py`
- `canvas_app/common/packet.py`
- `canvas_app/perception/hands.py`
- `canvas_app/demo_cursor.py`
- `place_files.py`
- `PROJECT_STATUS.md`

Do **not** commit `backups/` and do **not** modify `.gitignore` or the backups folder as part of this task.

### Step 2 — Complete Phase 1: head-orientation estimation

Remaining Phase 1 work before Phase 2 begins:
- Implement `canvas_app/perception/face.py` (or equivalent) — MediaPipe FaceMesh landmarks → head-yaw and head-pitch estimation → `FramePacket.head_yaw` / `head_pitch`.
- Extend `demo_cursor.py` (or a companion script) to display head-orientation output alongside hand tracking for verification.
- Record informal performance results for the combined hand + face pipeline on macOS.

### Step 3 — Complete Phase 1: offline speech input

Phase 1 speech scope is limited to the **perception layer** only:
- Implement `canvas_app/perception/speech.py` — Vosk microphone capture on a background thread → timestamped `WordEvent` objects → populated `FramePacket.words`.
- Use `vosk-model-small-en-us-0.15` with the `VOSK_GRAMMAR` restricted word list from `vocabulary.py`.
- Verify that `sounddevice` captures at 16 kHz on macOS and that recognised word timestamps align with `time.perf_counter()`.

> [!NOTE]
> Phase 1 speech work stops at raw word delivery into `FramePacket.words`.
> **Command interpretation, intent mapping, and spoken confirmation protocol**
> (e.g. requiring "confirm" before `clear` executes) are Phase 5 responsibilities,
> not Phase 1. Do not implement command logic here.

### Step 4 — Begin Phase 2: live digital canvas

Only after Steps 2 and 3 are complete and committed. Scope (to be confirmed before starting):
- Implement `canvas_app/canvas/` — shape model, renderer, and command executor.
- Support the commands in `GESTURE_TO_COMMAND` (mapping frozen — see §1c).
- Wire the cursor and pointing ray to shape selection and placement.

---

## 11. Testing and Git

### Tests actually performed

| Test | Method | Result |
|---|---|---|
| Package imports (numpy, opencv, mediapipe, torch, vosk, sounddevice) | `.venv/bin/python -c "import ..."` — manual test of this subset only | All import successfully ✅ |
| Package imports — full set (also sklearn, pandas, matplotlib) | Covered by `check_env.py` logic, but `check_env.py` has **not been run** this session | Unknown — `check_env.py` full run pending |
| Python version | `.venv/bin/python --version` | 3.11.18 ✅ |
| `py_compile` on `demo_cursor.py` | `.venv/bin/python -m py_compile canvas_app/demo_cursor.py` | No syntax errors ✅ |
| Live demo run — `demo_cursor.py` | Interactive run on macOS, all 4 tags exercised | Passed — informal results in §6 ✅ |
| Clean shutdown on macOS | `q` key during live run | No errors ✅ |
| `check_env.py` full run | Not run this session | Unknown — no saved output |
| Windows run (any test) | Not performed | ❌ Pending |

### Git state

| Item | Value |
|---|---|
| Branch | `main` |
| Latest commit | `15a7f12` — *"Phase 0: Complete environment and project structure"* — 2026-11-27 12:09:02 +0530 |
| Commits ahead of origin | 0 (branch up to date with `origin/main`) |
| Remote | `https://github.com/Pavankumar202/live-interactive-motion-vision.git` |
| Staged changes | None |
| Untracked files | `PROJECT_STATUS.md`, `backups/`, `canvas_app/common/camera.py`, `canvas_app/common/config.py`, `canvas_app/common/packet.py`, `canvas_app/demo_cursor.py`, `canvas_app/perception/hands.py`, `place_files.py` |

> [!IMPORTANT]
> All Phase 1 hand-tracking source files and this document are **untracked and uncommitted**.
> Nothing has been staged or pushed.
> Owner approval of this document is required before any commit proceeds.
