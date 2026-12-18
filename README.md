# multimodal-intent-fusion

A hands-free augmented-reality maintenance assistant for a **fictional "TF-1" jet engine**, driven by
**voice, hand gestures and head direction**, with a voice assistant called **Nova**. It is a BCI586 mini
project on one question: when someone uses several inputs at once, did they mean a command at all
(Stage 1), and which command on which part did they mean (Stage 2), even when the inputs are noisy or
contradict each other?

Everything runs on one Windows laptop (camera, microphone, NVIDIA GPU). The engine, its parts, part
numbers, faults and sensor readings are invented demo data; no real manufacturer is involved.

---

## Contents

1. [What it does](#1-what-it-does)
2. [How to use it](#2-how-to-use-it)
3. [The method: two-stage intent fusion](#3-the-method-two-stage-intent-fusion)
4. [Architecture](#4-architecture)
5. [Components in detail](#5-components-in-detail)
6. [Results](#6-results)
7. [Setup](#7-setup)
8. [Running it](#8-running-it)
9. [Optional cloud brains, web search and nightly learning](#9-optional-cloud-brains-web-search-and-nightly-learning)
10. [Training and evaluation](#10-training-and-evaluation)
11. [Tests](#11-tests)
12. [Repository layout](#12-repository-layout)
13. [Data, privacy and safety](#13-data-privacy-and-safety)
14. [Known limits](#14-known-limits)
15. [Datasets, models and licences](#15-datasets-models-and-licences)
16. [Team and credits](#16-team-and-credits)

---

## 1. What it does

**The demo scene.** A 3-D TF-1 turbofan (nacelle, spinner, fan case, 18 fan blades, 12 case bolts,
booster, 3 compressor stages, combustor, turbines, exhaust, 4 EGT probes, 2 vibration sensors, 6 harness
connectors: 53 selectable parts) with a work order of three faults: a cracked fan blade 7, a loose
fan-case bolt 4 and EGT probe 2 reading hot. The user finds and fixes them hands-free:

- **Guided repair:** step-by-step procedures with torque specs and safety warnings, part cards with live
  (simulated) sensor readings, exploded and X-ray views, voice notes, an audit trail and a printable report.
- **Commands:** inspect, remove, replace, tighten, mark, explode, assemble, next / previous step, undo,
  complete (sign-off) and reset. Risky or irreversible ones ask first; sign-off and reset need the
  verified technician (Face ID + liveness).
- **Three ways to point at things:** say the part ("tighten bolt 4"), point at it with a finger (hold
  0.6 s to lock it), or look at it (head direction, calibrated by following a moving dot).
- **The research made visible:** an equation panel shows, for every command, each input's probability and
  trust weight, the scores, the margin and why the system executed, asked or ignored.
- **Nova, the assistant:** answers questions about the job and the world, acts on the engine with tools,
  remembers people, gives the weather and news, sets reminders, speaks up when a sensor goes over its limit,
  and coaches a lost user.
- **Test mode:** a separate canvas of circles where spacing and background noise are controlled, used for
  all measurements (conflict trials). The demo scene is never used for evaluation.

---

## 2. How to use it

| To do this | Do this |
|---|---|
| Switch the system on | Wave (open hand side to side near your face), say "Hey Nova", or tap the glowing orb |
| Give a command | "Hey Nova, inspect fan blade 7", or look at the screen and just say "remove this" |
| Pick a part by hand | Point with one finger and hold still about half a second until the ring fills ("Locked") |
| Act on the locked part | Say "tighten this", pinch, or make a gesture |
| Answer a question | Say "yes" / "no" / "the first one", thumbs up / thumbs down, or pinch the button |
| Hold and move the engine | Raise both hands open and hold still until the bar fills; pull apart = zoom in, push together = zoom out, move both = turn / tilt; drop a hand to let go |
| Ask Nova anything | "Hey Nova, what should I do next?", "what's the weather?", "any cricket news?", "remind me in 10 minutes to re-check the torque" |
| Get help | "Hey Nova, help", "I'm lost", "what can I say?" |
| Quiet Nova | "Be quiet" (safety alerts still play); "you can talk again" |

**Gestures** (one hand):

| Gesture | Does |
|---|---|
| Point and hold | Lock a part |
| Pinch | Tap: open a part or press a button |
| Thumbs up / down | Yes / no |
| Wave | Switch the system on |
| Loop (draw a circle with the index finger) | Inspect |
| Peace sign | Mark |
| Swipe down | Remove (asks first) |
| Swipe left | Undo |
| Fist | Reset the whole job (technician only) |
| Both hands open, held still | Hold the engine (zoom / turn / tilt) |

Strangers need no setup: everything works for someone the system has never seen. An optional one-minute
setup (Face ID + two examples of each gesture) personalises gesture recognition.

---

## 3. The method: two-stage intent fusion

```
Score(c,p) = G_toggle · I_intent · [ Σ_k w̃_k(t) · P_k(c,p)  −  λ_c · F(p) ]     k ∈ {voice, gesture, gaze}
P_k(c,p)   = P_k(c) × P_k(p | c)                         (c, p) = (command, part) candidate
u_k        = w_k · r_k · exp(−(t_ref − t_k)² / 2σ_t²)     σ_t = 0.8 s, input dropped if r_k < 0.05
w̃_k        = u_k / Σ_m u_m                               signal gate: Σ_k u_k ≥ 0.225, else "say that again"
F(p)       = 1 − exp(−Σ_j exp(−d_pj² / 2s²))             s = 2.5 · max(r): crowding friction
```

**Stage 1: did the user mean a command?**
- `G_toggle` ∈ {0,1} is the engagement switch: on with a wave, "Hey Nova" or the orb; off only from the UI.
- `I_intent` ∈ {0,1} is the intent gate. It rejects incidental movement (reaching, scratching, talking with
  the hands). It is a learned logistic-regression gate on gesture features, with hard safety rules on top;
  its threshold keeps false activations at or below about 1% on people held out from training.

**Stage 2: which command, which part?**
- Each input gives a probability over (command, part) candidates, factored as P(command) × P(part | command).
- Each input's trust `w̃_k` is a base weight (voice 0.45, gesture 0.45, gaze 0.1: voice and hand are equal, so the clearer one wins and a tie asks) × its current reliability
  `r_k` (speech confidence, tracking quality, calibration error) × how close in time it is to the moment
  the user referred to (`t_ref` = the word "this"/"that", else the gesture's start, else speech start).
- An input with no opinion (for example "mark *this*" names no part) defers to the weighted consensus of the
  others, so it is not penalised.
- `F(p)` penalises parts crowded by close neighbours.
- **Risk tiers:** SAFE commands (inspect, mark, explode, assemble, next/previous step, undo) use λ 0.06,
  minimum score 0.18 and required lead 0.08. HIGH commands (remove, replace, tighten, complete, reset) use
  λ 0.12, minimum 0.32 and lead 0.15, so physical changes need a clearer, less crowded winner.

**Decision rules (in order):**
1. System off, or movement judged unintentional: ignore.
2. No command from any input: ignore.
3. Too little total signal (Σ u_k < 0.225): ignore and ask to repeat.
4. The command needs a part and nothing indicates one: ask "which part?".
5. Speech and pointing are each at least 70% sure of different parts: for risky commands, ask which one; for
   safe ones (demo scene) the equation's winner is taken. The test canvas always asks.
6. The top two are within the required margin: ask, offering both.
7. The best score is below the minimum: ignore.
8. Sign-off / reset without the verified technician: refused, with the reason.
9. Irreversible, or "remove" from a gesture alone: confirm first.
10. Otherwise: execute.

An optional learned weight network (trained on conflict-trial logs, initialised to reproduce the fixed
weights) replaces `w̃` only if it is more accurate on held-out people. The baselines it is compared with:
rule-based gating, a fixed speech-over-gesture rule and fixed-weight fusion.

---

## 4. Architecture

```
camera ─► HandTracker (2 hands, MediaPipe) ─┐
       ─► FaceTracker (head pose, blendshapes) ─► GazeMapper (smooth-pursuit calibration) ─┐
       ─► GestureRecognizer (6-model CNN ensemble, ONNX) + MediaPipe canned gestures ─┤
       ─► TwoHandGrab (open-hand detector) ─► 3-D view moves                          │
       ─► Face ID thread (ArcFace) ─► user / guest / liveness                         │
mic ─► VAD ─► Whisper (GPU) ─► wake word / look-to-talk ─► keyword parser + local LLM ─┤
                                                                                      ▼
  Runtime: episode = speech + gesture in a time window; reference time = the deictic word
  ─► evidence P_k ─► Stage 1 (G_toggle · I_intent) ─► Stage 2 (Σ w̃ P − λF, margin, conflict check)
  ─► execute / confirm / clarify / ignore ─► work order ─► FastAPI WebSocket ─► React + three.js UI
                                                   ▲
  Nova (agent with tools, cloud or local LLM) ─────┘  same rules as voice for every action
```

- **Back end:** Python 3.12, FastAPI + WebSocket + MJPEG video, SQLite (`data/app.db`) for profiles, Face ID
  data, every event and trial results, plus a plain-text JSONL log of every session.
- **Front end:** Vite + React 19 + TypeScript, React Three Fiber + three.js for the engine, Motion for
  spring animations; a dark "liquid glass" look (original icons and fonts, no third-party brand assets).
- The full WebSocket / REST contract is in [`docs/BACKEND.md`](docs/BACKEND.md).

---

## 5. Components in detail

### Perception (`canvas_app/perception/`)
- **Hands:** MediaPipe Hand Landmarker, both hands, mirrored selfie view with corrected handedness. The
  *active* hand (raised or pointing) drives the cursor; the cursor follows the index knuckle (stable while
  the fingers form a gesture), smoothed with a One Euro filter.
- **Point to lock** (`lock.py`): hover is "sticky" (a neighbour must be clearly closer to take over), and
  pointing at a part for 0.6 s locks it; gestures, "this" and part-less commands act on the locked part.
- **Head direction / gaze** (`gaze.py`): a 14 s smooth-pursuit calibration (follow a moving dot) fits a
  head-angle → screen map with lag search and outlier rejection, then 5 check dots measure the error. Gaze is
  the weakest input (an ordinary webcam): it is only used after a calibration that passes its check, with a
  low base weight.
- **Two-hand grab** (`grab.py`): both hands open, raised, level and apart, held still 0.5 s, grab the 3-D
  view. Pulling apart zooms in, moving turns / tilts like a mouse drag, and dropping a hand lets go. Other
  gestures are ignored while the view is held, and a gesture fired by the hands coming up is dropped.

### Gestures (`canvas_app/learning/`)
- **Classes (frozen order):** point, pinch_drag, swipe_down, peace, loop, swipe_left, fist, wave, none.
- **Features:** 32 frames × 21 joints × 5 values: wrist-relative hand shape and path from the first
  frame, both divided by hand size, plus a left/right flag.
- **Models compared:** 1D-CNN, GRU with attention, small Transformer and ST-GCN, all under 200k
  parameters and under 2 ms per window on CPU through ONNX Runtime. **Live model:** an ensemble of 6
  1D-CNN seeds averaged into one ONNX file (2.8 ms per window).
- **Data:** our own recordings (3 people), HaGRIDv2 hand landmarks (~22,000 people, turned into held-pose
  clips), Jester (swipes, waving), IPN Hand (people at their own webcams; official train/test split). Clips
  are never mirrored in augmentation (direction matters); augmentation varies finger lengths, foreshortening
  and a drifting hand path.
- **Run time:** a sliding 1 s window per hand, temperature-scaled softmax, confidence threshold (stricter for
  fist), two frames in a row, back to "none" before firing again; motion gestures must actually move; a fist
  only counts with the wrist in the upper 84% of the image (resting hands at the bottom edge read as fists).
- **Training is scored the way it runs:** each held-out recording is replayed frame by frame through the
  real recogniser, and recipes are chosen by that replay score, not by whole-clip accuracy.
- **Personal prototypes:** the optional one-minute setup stores embeddings of the user's own takes, blended
  with the network's output; rebuilt automatically when the model changes.

### Speech (`canvas_app/speech/`)
- Energy VAD with hysteresis and automatic gain → **Whisper large-v3-turbo** on the GPU (word timestamps, a
  natural-sentence prompt with the scene's words) → hallucination filter (low confidence, filler words,
  repetition loops).
- **Wake-word mode (default):** speech is acted on only if it starts with "Hey Nova", follows a bare "Hey
  Nova" within 8 s, or answers an open question. **Look to talk:** a short plain order said while facing the
  screen with moving lips counts without the name. A **lip check** drops speech from other people in the room
  (a face in view whose lips don't move), except right after the user called Nova.
- **Understanding:** a keyword parser (with misheard-word fixes such as "titan" → tighten, "bold" → bolt,
  and ordinals) and **qwen3.5:4b** via Ollama with JSON-schema output limited to valid commands and parts.
  Short, plain, clearly heard commands take a keyword fast path and skip the LLM.
- Safety guards from live testing: chatter can't trigger a command on the LLM's word alone; a "yes" only
  counts if it started after the question appeared; "thank you" from faint noise is never a yes.
- Vosk (offline) runs live captions and the wake-word spotter, and is the fallback recogniser.

### Nova, the assistant (`canvas_app/assistant/`)
- **Agent with tools** (`chat.py`, `tools.py`): `do_action`, `do_step` (do the fault's current procedure
  step), `part_info`, `add_note`, `set_view` (X-ray, home, zoom, turn), `set_reminder` / `cancel_reminders`,
  `remember` / `forget_memory`, `weather`, `news`, `web_search`. Every action goes through the same rules as
  voice (confirm risky steps, sign-off only for the verified technician). Answers stream sentence by
  sentence and are spoken aloud; the microphone ignores the app's own voice.
- **Grounded:** the prompt carries the live job (faults, every procedure step with specs and warnings, part
  cards, sensor readings, recent actions, the locked part, the last decision), so it never invents part
  numbers or torques; general questions are answered from its own knowledge.
- **Brains, in order** (`cloud.py`, `free_cloud.py`): Claude (if an Anthropic key is set) → a free cloud
  model (Google Gemini, then Groq; each rotates through models as free limits run out) → local qwen3.5:4b →
  a fixed offline answer. Any brain that fails before speaking is skipped at once.
- **Fast answers:** plain weather and news questions are answered by the app itself, without a model
  (`quick.py`: about 0.2–2.6 s). Questions that don't touch the engine or the job get a short prompt and only
  the outside-world tools (about 1 s to the first word instead of 4–10 s).
- **Online** (`web.py`): weather from Open-Meteo (the city named, else the browser's location if the user
  allows it, else a remembered city), news from Google News RSS, web search via Tavily if a key is set (else
  news headlines). No guessing a city.
- **Proactive** (`proactive.py`): greeting, sensor over limit, warnings before a risky step, "fault done,
  next is…?", an offer to inspect a faulty part you dwell on, idle nudges, and coaching tips when someone
  struggles twice. Offers become a yes/no sheet.
- **Carries jobs on:** "Hey Nova, fix the hot EGT probe" runs the steps, stopping at each consent.

### Self-learning (`canvas_app/selflearn/`)
Only with logging on (`--no-learning` turns it off); everything stays on the laptop.
- **Memory:** Nova remembers facts per signed-in person (and "workshop" facts); a guest's memories last one
  visit; it forgets only when asked.
- **Misheard words:** a failed spoken command followed by a working repeat teaches a word swap (after 3
  repeats, 5 for risky commands; never onto sign-off, reset, yes or no).
- **Outcomes:** executed-and-not-undone, confirmed or chosen = right; undone or refused = wrong. Gestures
  behind right decisions become new training clips (landmarks only), wrong ones become "none" clips.
- **Nightly** (`nightly.py`, Windows scheduled task at 3 am on mains power): with enough new clips it trains a
  new gesture ensemble and puts it live **only if it scores better on strangers**; the old one is backed up.
  Then the weight network is retrained, saved only if better on held-out people.

### Security (`canvas_app/security/`, `canvas_app/core/`)
- **Face ID:** 5-point alignment → ArcFace → identity by mean of top-3 similarities (accept ≥ 0.45 with a lead).
  Enrolment takes 4 samples at each of 5 head poses with quality checks; a face already enrolled is refused.
  The model adapts slowly to the signed-in user (anchors never change).
- **Liveness:** blink + head turn in random order. **Verified technician** = identified, allowed to sign
  off, liveness passed this session, and a full-strength match in the last 3 s.
- **Guest mode** for anyone else; strangers get a one-time "set up in a minute" offer.

### Maintenance scenario (`canvas_app/maintenance/scenario.py`)
Parts, commands with synonyms, faults, procedures (with torques and warnings), simulated sensors, the work
order with history, notes, sign-offs and a printable report. The job is saved after every change and resumes
after a restart (`--fresh-job` starts a new one).

### Experiments and evaluation (`canvas_app/trials/`, `canvas_app/evaluation/`)
- **Conflict trials:** test canvas with controlled spacing (0.26 / 0.15 / 0.09) × noise (pink noise played
  from the speakers, SNR measured) × condition (named by voice, pointed + "this", gesture only, voice vs
  pointing conflict, gaze + "this"). How to run them with friends: [`docs/TRIALS_GUIDE.md`](docs/TRIALS_GUIDE.md).
- `trials_eval` re-decides every trial offline as: proposed, fixed weights, no conflict check, no friction,
  and speech-over-gesture.
- `false_activations`: executed commands per minute during non-command activity, with no gate / rule gate /
  learned gate.
- `speech_bench`: speech understanding accuracy and latency on 102 phrasings.
- `stranger_eval`: gesture recognition on people never seen in training.
- `grab_false_starts`: how often the two-hand grab would start by accident.

---

## 6. Results

All numbers below are measured on this laptop (i9-14900HX, RTX 4070 Laptop GPU).

**Speech understanding** (102 phrasings incl. chatter, negation, questions, misheard words, pointing):

| Setup | Correct | Dangerous (wrong action) | Median latency |
|---|---|---|---|
| Keywords only | 80.4% | — | — |
| Hybrid keywords + qwen3.5:4b | **99.0%** | **0%** | 4 ms (57% skip the LLM), p90 1.8 s |
| LLM always (qwen3.5:4b) | ~97% | ~1% | 1.3 s |
| qwen3:4b / llama3.2:3b | 86% / 88% | ~10% | — |

Whisper with a natural-sentence prompt: 0% word errors on 20 held-out quiet, noisy phrases (about 190 ms);
the "hotwords" option made it worse (47–107% word errors) and is not used.

**Gestures on strangers** (IPN Hand test people + Jester validation people, never seen in training;
thresholds chosen on one half of the people, reported once on the other half):

| Model | Recall | Precision | Non-gesture ignored |
|---|---|---|---|
| Earlier model (3 people + Jester) | ~36% | — | — |
| **Live: 6-seed CNN ensemble** | **85.4%** | **96.3%** | **87.9%** |
| Ensemble mixing GRU / Transformer / ST-GCN | 85.6% | 94.6% | 82.7% |

Per gesture recall: fist 0.95, wave 0.91, point 0.82, swipe down 0.81, swipe left 0.79. Loop, pinch and
peace are not in those datasets and are tested on our own participants only.

**Two-hand grab, open-hand detector** (trained on HaGRIDv2, tested on 39,190 hands of people not in training):

| Detector | Recall | Precision |
|---|---|---|
| Hand-written finger rule | 100% | 31% |
| **Trained MLP** | **99.8%** | **97.0%** |

Resting hands in our recordings read as open 4% of the time (rule: 58%). On 65 minutes of IPN strangers'
non-gesture activity, one hand alone would start a grab 0.4 times a minute (rule: 2.9). Replaying the real
two-hand grab on the same videos with both hands tracked: **0 accidental grabs** (both hands were in view only
6% of that time, so this covers about 4 minutes of two-handed activity).

**Latency:**

| Path | Time |
|---|---|
| Typed / plain spoken command, keyword fast path | ~0.3–0.8 s to action |
| Whisper on a short command | ~0.2 s |
| Nova: general question (short prompt, cloud) | ~1.0 s to first word |
| Nova: weather / news (answered by the app) | 0.2–2.6 s |
| Nova: job question / action (full prompt) | ~1.1–3.5 s |
| Gesture ensemble on CPU | 2.8 ms per window |
| Perception (camera + hands + face) | 30 fps on mains power |

Conflict-trial and false-activation results need sessions with participants; the scripts are ready
(section 10) and results go into [`docs/final_report_updates.md`](docs/final_report_updates.md).

---

## 7. Setup

Windows 11 with an NVIDIA GPU is what it was built and tested on. Every script writes a `*_log.txt` next to
itself: look there first when something fails.

1. Install **Python 3.12**, **Git**, **Node.js** (for the front end) and **[Ollama](https://ollama.com)**.
2. Double-click `setup.bat`: it creates `.venv`, installs `requirements.txt` and downloads the MediaPipe models.
3. Double-click `tools\download_all.bat`: the CUDA build of PyTorch, Whisper models, the local LLMs
   (`ollama pull qwen3.5:4b`), the face-recognition model, HaGRID annotations and Jester (~25 GB).
   Then `tools\download_extra.bat`.
4. Build the front end once: `cd web`, `npm install`, `npm run build` (the server serves `web/dist`).
5. `run_tests.bat` should end with `TESTS_EXIT=0` in `test_log.txt`.

Check the machine: `check_env.bat`, `tools\sysinfo.bat`, `tools\camera_diag.bat`.

---

## 8. Running it

```
run_server.bat                                   # starts everything and opens http://127.0.0.1:8765
.venv\Scripts\python -m canvas_app.server.app    # the same from a terminal
```

Options: `--no-llm`, `--no-speech`, `--no-whisper`, `--no-faceid`, `--whisper-model distil-large-v3`,
`--gesture-model cnn`, `--always-listening` (act on all speech, not only after "Hey Nova"),
`--fresh-job`, `--no-cloud` (Nova local only), `--no-learning`.

**Deploying** (kiosk laptop, another PC, viewers on another screen, what a web version would need):
[`docs/DEPLOY.md`](docs/DEPLOY.md). One click for a demo: `tools\start_kiosk.bat` (server + full-screen app
window); `tools\install_autostart.bat` starts it at log-in.

For a demo: **plug the laptop in** (on battery tracking drops to ~8 fps), use good light on the face, close
heavy apps, make sure Ollama is running (`ollama list` shows qwen3.5:4b) and that every pre-flight item on
the start screen is green.

Other entry points: `tools\faceid_enroll.bat` (Face ID from the console), `tools\quick_setup.bat` (one-minute
personal gesture setup), `tools\record_gestures.bat` (volunteer recordings), `calibrate_gaze.bat`.

---

## 9. Optional cloud brains, web search and nightly learning

None of these is required: without them Nova runs on the local model and still has live weather and news.
Keys are stored in the Windows user environment by the scripts (never in the repo):

| Script | What it adds | Variables |
|---|---|---|
| `tools\set_claude_key.bat` | Nova on Claude | `NOVA_ANTHROPIC_KEY` |
| `tools\set_free_key.bat` | Free Gemini and/or Groq models | `NOVA_FREE2_KEY`, `NOVA_FREE2_URL`, `NOVA_FREE_KEY`, `NOVA_FREE_URL` (+ optional `*_MODEL`) |
| `tools\set_search_key.bat` | Full web search (Tavily, free tier) + a home city | `NOVA_SEARCH_KEY`, `NOVA_CITY` (optional `NOVA_REGION` for the news edition) |
| `tools\install_nightly.bat` | Nightly self-learning at 3 am | `tools\uninstall_nightly.bat` removes it |

Check them: `python -m tools.check_claude`, `python -m tools.check_free`, `python -m tools.check_web`.
What is sent to a cloud model: the question, the last few turns and the (fictional) job facts; never audio,
video or faces, and enrolled people's names are replaced by "the technician".

---

## 10. Training and evaluation

```
tools\extract_jester.bat                                      # Jester videos -> landmark clips
tools\pretrain.bat                                            # pre-train on HaGRID shapes, then Jester motion (GPU)
tools\record_gestures.bat                                     # record a participant
tools\train_all.bat                                           # leave-one-person-out ablation -> best recipe -> intent gate
python -m canvas_app.learning.hagrid_clips                    # HaGRID photos -> held-pose clips
python -m canvas_app.learning.ipn_import                      # IPN Hand videos -> clips
python -m canvas_app.learning.import_videos --src data\videos # friends' phone videos -> clips
python -m canvas_app.learning.train --model cnn --extra ... --final --seed N
python -m canvas_app.learning.ensemble <model dirs> --out <dir>
python -m canvas_app.learning.stranger_eval models\gesture --clips data\clips_ipn\test data\clips_jester\val --pick-tau
python -m canvas_app.learning.train_open_hand                 # two-hand grab open-hand detector
python -m canvas_app.learning.train_intent --model cnn        # intent gate
python -m canvas_app.learning.train_weights                   # weight network (after conflict trials)
python -m canvas_app.learning.benchmark                       # ONNX parity + CPU latency
python -m canvas_app.evaluation.trials_eval                   # trial results + baselines -> results/trials
python -m canvas_app.evaluation.false_activations             # false activations per minute
python -m canvas_app.evaluation.speech_bench                  # speech understanding (needs Ollama)
python -m canvas_app.evaluation.grab_false_starts [--two-hands]  # accidental two-hand grabs on IPN strangers
python -m canvas_app.selflearn.nightly --dry-run              # what tonight's self-learning would do
```

(Use `.venv\Scripts\python` on Windows.) Conflict trials: start test mode in the UI and follow
[`docs/TRIALS_GUIDE.md`](docs/TRIALS_GUIDE.md) (at least 3 people, about 15 minutes each).

---

## 11. Tests

```
.venv\Scripts\python -m pytest -q tests      # or double-click run_tests.bat
```

About 330 tests covering the equation and decision rules, gates, speech understanding and wake word, the
voice robustness fixes from live sessions, Nova's agent, tools, cloud fallbacks and quick answers, web
tools, self-learning, gesture recognition and training splits, dataset importers, the two-hand grab, Face
ID flows, the server API and the evaluation scripts. Every behaviour change comes with a test.

---

## 12. Repository layout

```
canvas_app/
  server/        runtime.py (the live loop), app.py (FastAPI, WebSocket, REST, video)
  fusion/        engine.py (the equation and rules), evidence.py, learned_weights.py
  gating/        G_toggle and I_intent
  perception/    hands, face, gaze, lock (point to lock), grab (two hands), canned gestures, wave
  learning/      features, models, training, recogniser, ensemble, dataset importers, stranger test
  speech/        audio + VAD, Whisper, Vosk, LLM, understanding, wake word, service
  assistant/     Nova: chat (agent), tools, cloud / free cloud brains, web, quick answers, proactive
  selflearn/     memory, misheard words, outcome tracker, nightly retraining
  security/      Face ID, liveness, onboarding
  core/          SQLite database, profiles
  maintenance/   the TF-1 scenario
  trials/        conflict-trial runner
  evaluation/    trials_eval, false_activations, speech_bench, grab_false_starts
  recording/     gesture recording sessions
  canvas/ ...    Pavan's earlier 2-D canvas demo (kept, not used by the server)
web/             React + three.js front end (src/scene = the engine, src/ui = panels, Nova, sheets)
tests/           pytest suite
tools/           double-click scripts (downloads, training, keys, nightly) and checks
docs/            BACKEND.md (API contract), HANDOFF.md (full project record), TRIALS_GUIDE.md,
                 WHAT_WE_BUILT.md (plain-language walkthrough), final_report_updates.md (report text)
```

---

## 13. Data, privacy and safety

- `data/`, `models/`, `logs/`, `results/`, keys and model weights are **never committed** (see `.gitignore`).
- Face data (ArcFace embeddings) stays on the laptop. Gesture recordings are stored as hand landmarks, never
  video; imported videos can be deleted after import.
- Self-learning keeps everything local; the start screen tells users that the system learns from use.
- Safety: irreversible and high-risk steps ask first; sign-off and reset need the verified technician; the
  demo never shows an error (every component degrades gracefully and reports its state in the pre-flight
  list).
- The engine and all its data are fictional. No real manufacturer names, logos or assets are used.

---

## 14. Known limits

- Gesture recognition for strangers is good but not product grade (85% recall); voice, point-and-hold and
  pinch are the dependable path, gestures are shortcuts. Only 3 people recorded; more people is the biggest lever.
- The two-hand grab's accidental-start test covers only ~4 minutes of two-handed activity (people in the
  public data mostly use one hand); there is no public data of deliberate two-hand grabs.
- Head direction (gaze) from an ordinary webcam is the weakest input: it is only used after a calibration that
  passes its check, and with a low weight.
- Liveness uses an ordinary webcam (blink + head turn): a replayed video could pass without a depth camera.
- Free cloud tiers have daily limits; Nova then falls back to the local 4B model (less knowledgeable, no
  expert answers).
- On battery the laptop throttles: tracking drops to ~8 fps. Plug it in.

---

## 15. Datasets, models and licences

| Resource | Use here | Licence |
|---|---|---|
| HaGRIDv2 (annotations only) | Hand-shape pre-training, held-pose clips, open-hand detector | CC BY-SA 4.0 variant |
| Jester (20BN) | Motion pre-training, swipes, waving | Research use |
| IPN Hand | Pointing, swipes, non-gestures; stranger test | CC BY 4.0 |
| MediaPipe hand / face / gesture models | Tracking | Apache 2.0 |
| Whisper (faster-whisper / CTranslate2) | Speech recognition | MIT |
| Vosk small models | Captions, wake word, fallback | Apache 2.0 |
| InsightFace ArcFace (buffalo_l) | Face ID | Non-commercial research only; **not redistributed** |
| qwen3.5:4b via Ollama | Local LLM | See the model card |

Check each licence before any non-academic use.

---

## 16. Team and credits

Built on Pavan's ([@Pavankumar202](https://github.com/Pavankumar202)) Phase 0–2 foundation
([live-interactive-motion-vision](https://github.com/Pavankumar202/live-interactive-motion-vision));
extended into the AR maintenance assistant, intent-fusion engine, Nova and the evaluation tooling by
Varun Gaurav. BCI586 mini project.
