# Deploying the TF-1 hands-free assistant

## What "deploying" means for this app

The system is an **edge app**: the camera, the microphone and the GPU that does the hand tracking, speech
recognition and the local language model all have to be on the **same computer**. The web page is only the
screen. So it is deployed the way a kiosk or a factory workstation is: one Windows PC with a webcam and an
NVIDIA GPU, running the server and showing the page full screen.

In its current form it can't simply be uploaded to a web host (Vercel, AWS, a VPS) for people to use with
their own webcam: the server reads the camera and microphone attached to the machine it runs on. Section 5
explains why running on the device is deliberate, and section 6 what a web version would take.

| Option | When | Effort |
|---|---|---|
| **1. The demo laptop as a kiosk** (recommended) | Demo day, judging, exhibitions | 5 minutes |
| 2. Install on another Windows PC | A second station, a teammate's machine | 1-2 hours (downloads) |
| 3. Let others watch on another screen | Projector, a second monitor, viewers on the same Wi-Fi | 10 minutes |
| A real web / cloud version (section 6) | Future work | Weeks (re-architecture) |

---

## 1. The demo laptop as a kiosk (recommended)

**One click:** double-click `tools\start_kiosk.bat`. It starts the server in a minimised window, waits
until it is up, then opens the app full screen in its own Edge window (no tabs or address bar).
- Close the app window: `Alt + F4`. Stop everything: close the minimised "TF-1 server" window.
- If the server crashes it restarts by itself (`run_server.bat` does that), so the page never stays dead.
- Log: `tools\start_kiosk_log.txt` and `server_log.txt`.

**Start by itself at log-in** (a dedicated demo laptop): double-click `tools\install_autostart.bat` once.
Remove with `tools\uninstall_autostart.bat`.

**Checklist before people try it:**
1. **Plug the charger in.** On battery the laptop throttles and hand tracking drops from 30 to ~8 fps.
2. Windows power mode "Best performance"; sleep and screen-off set to "Never" while plugged in.
3. Ollama running (it starts with Windows; check `ollama list` shows `qwen3.5:4b`).
4. Close heavy apps (browsers with many tabs, Cursor, VPN clients): hand tracking needs the CPU.
5. Light on the user's face, no strong light behind them; camera at eye height, about an arm's length away.
6. Start screen: every pre-flight item green (camera, hands, face, speech, gesture model...). A yellow
   "power" item means the charger is out.
7. Microphone: a quiet corner helps; the app ignores speech that doesn't start with "Hey Nova" (or a short
   order said facing the screen), so people talking nearby are not a problem.
8. Between visitors: start screen, "Reset work order" (also clears reminders and the guest's memory).
9. Internet is optional: without it Nova uses the local model and has no live weather/news.
10. Fallbacks if something misbehaves: the typed command box, tapping the buttons, and `run_server.bat
    --no-llm` (keywords only, fastest).

**Gaze:** head direction is only used after a gaze calibration that passes its check ("good" or "ok").
For strangers, skip calibration: voice, pointing and pinch are the reliable inputs.

---

## 2. Install on another Windows PC

**Hardware:** Windows 10/11, NVIDIA GPU with 6 GB+ (RTX 3060 or better; the demo laptop has an RTX 4070
Laptop 8 GB), 16 GB+ RAM, a webcam (720p is enough), a microphone, about 15 GB free disk (60 GB if you also
want the training datasets).

**Steps:**
1. Install Python 3.12, Git, Node.js (LTS) and Ollama.
2. `git clone https://github.com/varengaurav15-avg/multimodal-intent-fusion.git` and open the folder.
3. Double-click `setup.bat` (virtual environment, packages, MediaPipe models).
4. Double-click `tools\download_all.bat`, or for a run-only machine skip the datasets and just get:
   Whisper, `ollama pull qwen3.5:4b`, the face model and the Vosk models.
5. Copy the **trained models** from the demo laptop (they are not on GitHub). From
   `C:\Users\varen\Desktop\canvas-project-varun\models\` copy these to the same place on the new PC:

   | Copy | Why | Size |
   |---|---|---|
   | `models\gesture\` (at least `active.json`, `ensemble.onnx`, `ensemble.json`) | the trained gesture ensemble | 5 MB |
   | `models\intent\` | the learned intent gate | 5 KB |
   | `models\grab\open_hand.npz` | the two-hand grab's open-hand detector | 24 KB |
   | `models\whisper\large-v3-turbo\` | speech recognition (or let the download script fetch it) | 1.6 GB |
   | `models\face\` | Face ID (InsightFace buffalo_l: non-commercial licence, copy only for this project) | 600 MB |
   | `models\vosk-model-small-en-*` | captions and wake word | 120 MB |

   Do NOT copy `data\` (people's faces, recordings, Nova's memory) unless the same people will use the new
   machine; each machine should enrol its own users.
6. Build the page: in `web\`, run `npm install` then `npm run build`.
7. `run_tests.bat` (expect `TESTS_EXIT=0`), then `tools\start_kiosk.bat`.
8. Optional on the new PC: the free cloud model and search keys (`tools\set_free_key.bat`,
   `tools\set_search_key.bat`) and nightly learning (`tools\install_nightly.bat`). Keys are per Windows user
   and are never copied with the code.

**Update an installed PC later:** `git pull`, then in `web\` run `npm run build`, then restart the server.

---

## 3. Let others watch on another screen

- **Projector / second monitor:** plug it in and use "Duplicate" (Win + P) so the user sees the same screen.
- **Viewers on the same Wi-Fi (phones, other laptops):** start the server with
  `run_server.bat --host 0.0.0.0` and open `http://<laptop IP>:8765` on the other device (`ipconfig` shows
  the IP). Viewers see the engine, the equation panel and Nova, but **the inputs stay on the laptop**: its
  camera, its microphone, its user. Windows Firewall will ask once to allow Python on private networks.
- **Security:** the app has no login on its web page. Only do this on a trusted private network, never on
  public Wi-Fi, and never forward the port to the internet (anyone on the network could press buttons,
  delete profiles or read the event log).

---

## 4. Keeping a deployed machine healthy

- `server_log.txt` (errors), `logs\session_*.jsonl` (everything that happened), pre-flight list on the start screen.
- Nightly self-learning (if installed) runs at 3 am on mains power and only replaces the gesture model when the
  new one is better on strangers; its log is `tools\nightly_learn_log.txt`. Backups of replaced models are in
  `models\gesture_backup_nightly_<date>`.
- Disk: logs grow ~1 MB per hour of use; delete old `logs\` files now and then.
- Privacy: face data and recordings never leave the machine. To wipe a person while the server runs (no
  button for it in the UI yet), in PowerShell: `Invoke-RestMethod -Method Delete http://127.0.0.1:8765/api/profiles/<id>`
  (ids: `.venv\Scripts\python -m canvas_app.core.db`).

---

## 5. Why it runs on the device, not as a website (a design choice)

Browsers *can* use a webcam, a microphone and the GPU (getUserMedia, WebGPU), so a web version is possible.
The system runs on the device on purpose:

1. **Biometric privacy.** Face ID embeddings, faces, voices and hand movements never leave the machine. A
   hosted version would either send video and audio to a server or keep biometric templates for many users:
   both need consent handling and secure storage under data-protection law (India's DPDP Act 2023, GDPR).
2. **The real use is a station on site.** Hands-free maintenance assistants run on a headset or workstation
   in a hangar or factory, often with poor or no internet. This works fully offline (Nova falls back to the
   local model); a website would stop when the connection does.
3. **Latency and reliability.** Hand tracking runs at 30 fps and a command executes ~0.3-0.8 s after speech
   ends. A round trip to a server for every frame or utterance adds delay and a point of failure, and a demo
   judged by strangers must not fail.
4. **Model size.** Whisper large-v3-turbo (1.6 GB), the 4B language model (~3 GB) and the face model
   (0.6 GB) would have to download into every visitor's browser and run on whatever GPU they have, often an
   integrated one, which can't do it in real time. The alternative, a rented cloud GPU, costs money every hour
   and brings back points 1-3.
5. **Measurements need fixed hardware.** Latencies, false activations and recognition rates are only
   comparable on the same camera, microphone and GPU.

What the project does deploy is a self-contained edge station: one-click kiosk start, automatic restart
after a crash, pre-flight checks of every component, and nightly self-learning that only goes live when it
is better.

## 6. What a real web / cloud version would take (future work)

To let anyone use it from their own browser, the inputs must come from the user's device instead of the server:
1. The page captures the camera and microphone itself (`getUserMedia`) and either runs hand tracking in the
   browser (MediaPipe has a web version) and sends landmarks, or streams video/audio to the server (WebRTC).
2. Speech recognition on a cloud GPU (or in the browser), the language model on a cloud API.
3. User accounts and authentication for the web page, HTTPS, per-user sessions (the server today has one
   global session: one user at a time).
4. Face ID would need consent handling and secure storage of biometric data under privacy law.
5. Hosting: a GPU server (cloud VM with an NVIDIA GPU) behind HTTPS, or a split: static page on a web host,
   inference API on the GPU server.

That is a re-architecture (weeks, not hours), so for the project and the demo the kiosk deployment above is
the right one.
