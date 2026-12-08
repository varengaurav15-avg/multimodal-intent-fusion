# multimodal-intent-fusion

A hands-free AR maintenance assistant for a (fictional) TF-1 jet engine, driven by **voice, hand gestures and head direction**. It is a BCI586 mini project on deciding *whether* the user meant to give a command and *which* command and part they meant, when the inputs are noisy or disagree.

## The idea in one equation

```
Score(i) = G_toggle · I_intent · [ Σ_k w_k · P_k(i)  −  λ · F(i) ]      k ∈ {voice, gesture, gaze}
```

- **Stage 1, intent gating.** `G_toggle` is an on/off switch (wave near your face). `I_intent` is a gate that rejects incidental movement (reaching, scratching, talking with your hands).
- **Stage 2, scoring.** Each input gives a probability over candidates `i = (command, part)`, factored as `P_k(command) × P_k(part | command)`. `w_k` is how much each input is trusted right now (it drops with noise or poor tracking). `F(i)` penalises crowded parts.
- **Decision.** The system executes on a clear winner. It asks a question when the top two are close or when speech and pointing disagree, asks for confirmation on anything that can't be undone, and only lets the verified technician sign off.

## What's inside

| Area | What it does | Code |
|---|---|---|
| Perception | MediaPipe Hand Landmarker (both hands), Face Landmarker (head pose, blink), smooth-pursuit gaze calibration | `canvas_app/perception/` |
| Gestures | 4 small temporal models (1D-CNN, GRU, Transformer, ST-GCN), ONNX at run time; MediaPipe's own recogniser as a second opinion | `canvas_app/learning/` |
| Speech | Whisper (GPU, word timestamps) + local LLM via Ollama, constrained to valid commands/parts; Vosk grammar as fallback | `canvas_app/speech/` |
| Fusion | The equation above, gates, clarify/confirm rules, optional learned weights | `canvas_app/fusion/`, `canvas_app/gating/` |
| Security | Face ID-style enrolment (ArcFace), blink/turn liveness, guest mode | `canvas_app/security/`, `canvas_app/core/` |
| Scenario | TF-1 parts, faults, repair procedures, sensors, sign-off, audit trail, report (all fictional) | `canvas_app/maintenance/` |
| Server | FastAPI + WebSocket + MJPEG for the web front end | `canvas_app/server/` |
| Experiments | Conflict trials (spacing × noise × condition) with ground truth | `canvas_app/trials/` |

Details: [`docs/BACKEND.md`](docs/BACKEND.md). Report text: [`docs/final_report_updates.md`](docs/final_report_updates.md).

## Setup (Windows 11, NVIDIA GPU recommended)

1. Install **Python 3.12**, **Git** and **[Ollama](https://ollama.com)**.
2. Double-click `setup.bat`. It creates `.venv`, installs `requirements.txt` and downloads the MediaPipe models.
3. Double-click `tools\download_all.bat`. It fetches the CUDA build of PyTorch, Whisper models, the local LLMs (`ollama pull qwen3.5:4b`), the face-recognition model, HaGRID annotations and Jester (~25 GB; Jester runs in the background). Then run `tools\download_extra.bat`.
4. `run_tests.bat` should end with `TESTS_EXIT=0` in `test_log.txt`.

Every script writes a `*_log.txt` next to it. Look there first when something fails.

## Run

- `run_server.bat` starts the system and opens http://127.0.0.1:8765. Useful options: `--no-llm`, `--no-speech`, `--whisper-model distil-large-v3`.
- Until the gesture models are trained, gestures use MediaPipe's built-in recogniser (fist, peace, thumbs up/down, wave).

## Train

1. `tools\extract_jester.bat` turns Jester videos into hand-landmark clips (~40 min, CPU).
2. `tools\pretrain.bat` pre-trains on public data: HaGRID hand shapes, then Jester motion (GPU).
3. Record participants through the UI (each gesture, both hands, plus free "none" movement).
4. `tools\train_all.bat` runs a leave-one-person-out comparison of training recipes, then trains the final models and the intent gate.
5. After conflict trials: `python -m canvas_app.learning.train_weights`.

## Data and privacy

`data/`, `models/` and logs are never committed. Face embeddings and recordings stay on the machine that recorded them. The engine, part numbers and readings are **fictional demo data**.

## Licences of third-party models and data

HaGRID (CC BY-SA 4.0 variant), Jester (research use), InsightFace ArcFace weights (non-commercial research only; not redistributed here), Whisper (MIT), MediaPipe (Apache 2.0). Check each before any non-academic use.

## Team

Built on Pavan's (@Pavankumar202) Phase 0–2 foundation ([live-interactive-motion-vision](https://github.com/Pavankumar202/live-interactive-motion-vision)); extended by Varun Gaurav.
