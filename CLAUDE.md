# CLAUDE.md: multimodal-intent-fusion

Hands-free AR maintenance assistant (fictional "TF-1" jet engine) controlled by voice, hand gestures
and head direction. BCI586 mini project. **Demo: 12 Dec 2026, judged by strangers who will try it.**

The full project record (decisions, environment, data, status, remaining tasks, front-end spec) is
imported below. Read it before starting any task.

@docs/HANDOFF.md
@docs/BACKEND.md

## Non-negotiables
- Work only in this repo. Never push to, or open PRs on, the `pavan` remote (Pavan's original repo).
- `origin` is PUBLIC. Never commit `data/`, `models/`, logs, face data, recordings, secrets or model
  weights. Show `git status` + diff summary before committing. Commit/push only when Varun asks.
- No real brands (engine makers, Apple logos/icons/fonts). Engine data is fictional.
- Demo must never show an error: degrade gracefully, surface status in the preflight/status pill.
- Gesture class names/order in `canvas_app/common/vocabulary.py` are frozen. Never mirror clips in augmentation.
- `.bat` files: CRLF line endings, log to `*_log.txt`. Varun runs them by double-click.
- Don't start two CPU-heavy jobs at once. Ask before anything that takes > 30 min or deletes data.
- When a change touches behaviour, add or update a test in `tests/` and run the suite.

## Commands (Windows, from the repo root)
```
.venv\Scripts\python -m pytest -q tests                  # all tests (352)
.venv\Scripts\python -m canvas_app.core.db                # what's in data/app.db (SQLite)
.venv\Scripts\python -m canvas_app.learning.benchmark     # ONNX parity + CPU latency of the 4 models
.venv\Scripts\python -m canvas_app.server.app             # live system on http://127.0.0.1:8765
    flags: --no-llm --no-speech --no-whisper --no-faceid --whisper-model distil-large-v3 --gesture-model cnn --always-listening --fresh-job --no-cloud --no-learning
.venv\Scripts\python -m canvas_app.selflearn.nightly [--dry-run] [--force]  # nightly self-learning (scheduled 3 am: tools\install_nightly.bat)
.venv\Scripts\python -m tools.check_web                 # Nova's weather / news / web search
.venv\Scripts\python -m canvas_app.learning.import_videos --src data\videos   # friends' gesture videos -> clips (+ stranger test)
.venv\Scripts\python -m canvas_app.learning.pretrain_hagrid --ann data\hagrid\annotations --model all
.venv\Scripts\python -m canvas_app.learning.pretrain_jester --model all
.venv\Scripts\python -m canvas_app.learning.train --model all [--init models\pretrained\{model}_jester.pt] [--extra data\clips_jester\train] [--final] [--tag _x]
.venv\Scripts\python -m canvas_app.learning.hagrid_clips                 # HaGRID photos -> held-pose clips (data\clips_hagrid)
.venv\Scripts\python -m canvas_app.learning.jester_extract --set more    # Jester wave + loop (data\clips_jester_more)
.venv\Scripts\python -m canvas_app.learning.ipn_import                   # IPN Hand videos -> clips (data\clips_ipn\{train,test})
.venv\Scripts\python -m canvas_app.learning.stranger_eval models\gesture --clips data\clips_ipn\test data\clips_jester\val --pick-tau   # test on strangers
.venv\Scripts\python -m canvas_app.learning.ensemble models\candidates\a_s0 models\candidates\a_s1 --out models\candidates\a_ens   # seed ensemble
.venv\Scripts\python -m canvas_app.learning.train_open_hand       # two-hand grab: open-hand detector (HaGRIDv2)
.venv\Scripts\python -m canvas_app.evaluation.grab_false_starts [--two-hands]   # grab: accidental starts on IPN strangers
tools\start_kiosk.bat                                           # demo: server + full-screen app window (docs\DEPLOY.md)
.venv\Scripts\python -m canvas_app.learning.train_intent --model cnn
.venv\Scripts\python -m canvas_app.learning.train_weights
.venv\Scripts\python -m canvas_app.evaluation.trials_eval        # trial results + baselines -> results/trials
.venv\Scripts\python -m canvas_app.evaluation.false_activations  # false activations/min, gate variants
.venv\Scripts\python -m canvas_app.evaluation.speech_bench       # speech understanding accuracy (needs Ollama)
cd web && npm install && npm run dev                      # front end (to be built); npm run build -> web/dist
```
Double-click equivalents: `run_tests.bat`, `run_server.bat`, `tools\pretrain.bat`, `tools\train_all.bat`.
Ollama must be running (`ollama list` should show qwen3.5:4b).

## Where things are
- `canvas_app/server/runtime.py`: the live loop (perception, episodes, decisions, Face ID, calibration, recording)
- `canvas_app/server/app.py`: FastAPI: `/ws`, `/video.mjpg`, `/api/*`; serves `web/dist`
- `canvas_app/fusion/engine.py`: the scoring equation and decision rules; `fusion/evidence.py`: inputs → probabilities
- `canvas_app/gating/gates.py`: G_toggle and I_intent
- `canvas_app/speech/`: audio/VAD, Whisper, Vosk, LLM, understanding, service
- `canvas_app/assistant/`: "Nova": agent grounded in the live job (chat.py), its tools (tools.py), weather/news/web search (web.py), quick weather/news answers without the model (quick.py) + speaking up on its own (proactive.py)
- `canvas_app/selflearn/`: learning from use: Nova's memory, misheard words, outcomes + gesture clips, nightly retrain (only if better)
- `canvas_app/security/face_id.py`, `canvas_app/core/profiles.py`: Face ID, liveness, profiles
- `canvas_app/maintenance/scenario.py`: TF-1 parts, commands, faults, procedures, work order, report
- `canvas_app/perception/`: hands, face, gaze (pursuit calibration), canned gestures + wave detector
- `canvas_app/learning/`: features, models, train (LOPO, CUDA), pretrain_hagrid/jester, jester_extract,
  recognizer, enrollment, train_intent, benchmark; `canvas_app/fusion/learned_weights.py` + `learning/train_weights.py`
- `canvas_app/trials/runner.py`: conflict trials; `canvas_app/evaluation/`: trials_eval (baselines), false_activations, speech_bench
- Old 2-D canvas demo (Pavan's Phase 2, not used by the server): `canvas_app/canvas/`, `demo_cursor.py`,
  `perception/speech.py`, `run_demo.bat`
- Report text: `docs/final_report_updates.md` (keep it in sync when the method changes)

## Next steps (in order)
1. ~~Re-run tests + benchmark~~ and ~~first live run~~: done 9 Dec (see HANDOFF section 6). Laptop must be
   plugged in. Still untried with a person at the camera: Face ID + liveness, gaze calibration, spoken commands.
2. ~~LLM latency~~ and ~~pre-training~~ done: keyword fast path + qwen3.5:4b (99%, 0% dangerous on the speech benchmark).
3. Front end: built 10 Dec in `web/` (`npm run build` -> served at http://127.0.0.1:8765). New scoring
   equation (risk tiers, time-weighted w̃, signal gate) done 10 Dec evening. Pending: live test with speech on;
   gesture UX (pinch to select, wave only switches on, on-screen guide): proposed, waiting for Varun.
4. Recording sessions → `train_all` → `active.json` → intent gate.
5. Conflict trials (how: `docs/TRIALS_GUIDE.md`, ≥ 3 people) → weight network → run the evaluation
   scripts → results into the report. This is what Objective 3 (vs rule-based baselines) still needs.
6. Rehearsal with a stranger; freeze on 11 Dec.
