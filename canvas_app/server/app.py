"""FastAPI server: the bridge between the Python runtime and the web front end.

Run:  python -m canvas_app.server.app            (or run_server.bat)
      python -m canvas_app.server.app --no-speech --no-llm --port 8765

  GET  /                     front end (web/dist) or a status page if it is not built yet
  WS   /ws                   live state (~20 Hz) + events; the UI sends targets / answers back
  GET  /video.mjpg           camera with hand skeleton overlay
  GET  /api/...              catalog, preflight, profiles, report, recording counts ...
  POST /api/...              Face ID enrollment, gaze calibration, recording, mode, notes ...
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from canvas_app.maintenance.scenario import PARTS, catalog
from canvas_app.server.runtime import Runtime, RuntimeOptions

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEB_DIST = PROJECT_ROOT / "web" / "dist"
log = logging.getLogger("server")


def _json_default(o: Any) -> Any:
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _finite(o: Any) -> Any:
    """NaN / infinity -> None, recursively (numpy values converted first)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    try:
        import numpy as np
        if isinstance(o, (np.generic, np.ndarray)):
            return _finite(o.tolist())
    except ImportError:
        pass
    return o


def dumps(obj: Any) -> str:
    """Strict JSON for the browser. Python writes NaN for a missing number (e.g. hand speed of a
    voice-only command), which JSON.parse rejects: the whole message, a decision included, was lost."""
    try:
        return json.dumps(obj, default=_json_default, separators=(",", ":"), allow_nan=False)
    except ValueError:
        return json.dumps(_finite(obj), default=_json_default, separators=(",", ":"), allow_nan=False)


class Hub:
    """Fans runtime events out to every connected WebSocket."""

    def __init__(self, rt: Runtime) -> None:
        self.rt = rt
        self.clients: Set[asyncio.Queue] = set()
        self.recent: List[Dict[str, Any]] = []        # last events, replayed to new clients

    async def pump(self) -> None:
        while True:
            moved = 0
            while True:
                try:
                    ev = self.rt.events.get_nowait()
                except Exception:  # noqa: BLE001 - queue.Empty
                    break
                moved += 1
                if ev["type"] in ("decision", "action", "transcript", "assistant", "toast", "user"):
                    self.recent = (self.recent + [ev])[-30:]
                for q in list(self.clients):
                    if q.qsize() < 500:
                        q.put_nowait(ev)
            await asyncio.sleep(0.01 if moved else 0.03)


def create_app(opts: Optional[RuntimeOptions] = None, runtime: Optional[Runtime] = None) -> FastAPI:
    rt = runtime or Runtime(opts)
    hub = Hub(rt)
    trials_ref: Dict[str, Any] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        rt.start()
        task = asyncio.create_task(hub.pump())
        yield
        task.cancel()
        tr = trials_ref.get("runner")
        if tr is not None:
            tr.stop()
        await asyncio.to_thread(rt.stop)

    app = FastAPI(title="TF-1 hands-free maintenance assistant", lifespan=lifespan)
    app.state.rt = rt

    # ------------------------------------------------------------------ live channel
    @app.websocket("/ws")
    async def ws(sock: WebSocket) -> None:
        await sock.accept()
        q: asyncio.Queue = asyncio.Queue()
        hub.clients.add(q)
        await sock.send_text(dumps({"type": "hello", "catalog": catalog(), "preflight": rt.preflight,
                                    "workorder": rt.work.state(), "profiles": rt.store.list(),
                                    "recent": hub.recent, "state": rt.snapshot()}))

        async def sender() -> None:
            last_state = 0.0
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=0.05)
                    await sock.send_text(dumps({"type": "event", "event": ev}))
                except asyncio.TimeoutError:
                    pass
                now = time.perf_counter()
                if now - last_state >= 0.05:
                    last_state = now
                    await sock.send_text(dumps({"type": "state", "state": rt.snapshot()}))

        async def receiver() -> None:
            while True:
                msg = json.loads(await sock.receive_text())
                handle_client_message(msg)

        try:
            await asyncio.gather(sender(), receiver())
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            hub.clients.discard(q)

    def handle_client_message(msg: Dict[str, Any]) -> None:
        kind = msg.get("type")
        if kind == "targets":
            rt.set_ui_targets(msg.get("items", []))
        elif kind == "resolve":
            rt.ui_resolve(str(msg.get("action")), msg.get("index"))
        elif kind == "command":
            rt.ui_command(str(msg.get("command")), msg.get("target"), str(msg.get("how") or "ui"))
        elif kind == "toggle":
            rt.set_toggle(bool(msg.get("on")))
        elif kind == "wake":               # the user tapped the assistant's orb: same as "Hey Nova"
            rt.ui_wake()
        elif kind == "speaking":           # UI text-to-speech started/stopped: ignore our own voice
            rt.set_speaking(bool(msg.get("on")))
        elif kind == "location":           # the browser's location after the user allowed it, or a refusal
            rt.set_location(msg.get("lat"), msg.get("lon"), bool(msg.get("denied")))
        elif kind == "proactive":          # UI switch: may the assistant speak up on its own?
            rt.set_proactive(bool(msg.get("on")), announce=False)
        elif kind == "text":
            threading.Thread(target=typed_command, args=(str(msg.get("text", "")),), daemon=True).start()
        elif kind == "trial_target_hit":
            tr = trials_ref.get("runner")
            if tr is not None:
                tr.ui_event(msg)

    def typed_command(text: str) -> None:
        """Typed fallback (noisy room / no mic): same understanding pipeline as speech."""
        from canvas_app.speech.asr import Transcript
        from canvas_app.speech.understanding import SpeechUnderstanding
        und = rt.speech.understanding if rt.speech is not None else SpeechUnderstanding(rt.engine.commands.values())
        tr = Transcript(text=text, confidence=1.0, model="typed")
        interp = und.interpret(tr, rt.targets(), rt.work.context_text(), rt.pending is not None,
                               use_llm=rt.speech is not None,
                               agent=rt.assistant.agent_mode and rt.speech is not None and rt.mode == "demo")
        interp.source = f"typed/{interp.source}"
        rt.inject_speech(interp)

    # ------------------------------------------------------------------ video
    @app.get("/video.mjpg")
    async def video() -> StreamingResponse:
        async def frames():
            last = 0
            while True:
                jpg, last = await asyncio.to_thread(rt.latest_jpeg, last, 1.0)
                if jpg is None:
                    await asyncio.sleep(0.2)
                    continue
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + \
                    b"\r\n\r\n" + jpg + b"\r\n"
        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    # ------------------------------------------------------------------ read-only API
    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {"ok": True, "fps": rt.fps, "mode": rt.mode}

    @app.get("/api/catalog")
    def get_catalog() -> Dict[str, Any]:
        return catalog()

    @app.get("/api/preflight")
    def preflight() -> Dict[str, Any]:
        return rt.preflight

    @app.get("/api/state")
    def state() -> JSONResponse:
        return JSONResponse(json.loads(dumps(rt.snapshot())))

    @app.get("/api/workorder")
    def workorder() -> Dict[str, Any]:
        return rt.work.state()

    @app.get("/api/report")
    def report() -> JSONResponse:
        return JSONResponse(json.loads(dumps(rt.work.report())))

    @app.get("/api/report.html", response_class=HTMLResponse)
    def report_html() -> str:
        return render_report(rt.work.report())

    @app.get("/api/profiles")
    def profiles() -> List[Dict[str, Any]]:
        return rt.store.list()

    # ------------------------------------------------------------------ Face ID
    @app.post("/api/faceid/enroll")
    def enroll(name: str = Body(...), role: str = Body("technician")) -> Dict[str, Any]:
        try:
            return rt.start_enrollment(name, role)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/faceid/cancel")
    def enroll_cancel() -> Dict[str, Any]:
        rt.cancel_enrollment()
        return {"ok": True}

    @app.post("/api/faceid/verify")
    def verify() -> Dict[str, Any]:
        if rt.user.id == "guest":
            raise HTTPException(400, "No enrolled user recognised")
        rt.start_liveness()
        return {"ok": True}

    @app.post("/api/user/guest")
    def guest() -> Dict[str, Any]:
        from canvas_app.server.runtime import GUEST
        rt._set_user(GUEST)                               # noqa: SLF001 - explicit "use as guest"
        return rt.user_view()

    @app.delete("/api/profiles/{user_id}")
    def delete_profile(user_id: str) -> Dict[str, Any]:
        if user_id not in rt.store.profiles:
            raise HTTPException(404, "unknown profile")
        rt.store.delete(user_id)
        if rt.user.id == user_id:
            from canvas_app.server.runtime import GUEST
            rt._set_user(GUEST)                           # noqa: SLF001
        return {"ok": True}

    # ------------------------------------------------------------------ gaze calibration
    @app.post("/api/calibrate/start")
    def calibrate() -> Dict[str, Any]:
        try:
            return rt.start_calibration()
        except RuntimeError as exc:
            raise HTTPException(400, str(exc)) from exc

    # ------------------------------------------------------------------ gesture recording
    @app.get("/api/record/info")
    def record_info() -> Dict[str, Any]:
        from canvas_app.recording.recorder import INSTRUCTIONS, WINDOW_S, dataset_counts
        return {"instructions": INSTRUCTIONS, "durations": WINDOW_S, "counts": dataset_counts()}

    @app.post("/api/record/start")
    def record_start(label: str = Body(...), hand: str = Body("right"), duration: Optional[float] = Body(None),
                     user: Optional[str] = Body(None)) -> Dict[str, Any]:
        try:
            return rt.recorder.start(label, hand, user or rt.user.id, duration=duration)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/record/cancel")
    def record_cancel() -> Dict[str, Any]:
        rt.recorder.cancel()
        return {"ok": True}

    @app.post("/api/record/delete_last")
    def record_delete_last() -> Dict[str, Any]:
        return {"deleted": rt.recorder.delete_last()}

    @app.get("/api/setup/plan")
    def setup_plan(hand: str = "right") -> Dict[str, Any]:
        """The one-minute gesture setup for a new user: 2 takes of each gesture, one hand."""
        from canvas_app.security.onboarding import setup_plan as plan
        if hand not in ("right", "left"):
            raise HTTPException(400, "hand must be right or left")
        return plan(hand)

    @app.post("/api/gestures/enroll")
    def gesture_enroll() -> Dict[str, Any]:
        """Personal gesture prototypes from this user's own recorded clips."""
        if rt.user.id == "guest":
            raise HTTPException(400, "Enroll your face first")
        if rt.recognizer is None:       # takes are kept; prototypes get built when a model loads
            return {"ok": True, "pending": True,
                    "message": "Saved. Your gestures will be personalised once the gesture model is ready."}
        from canvas_app.learning.enrollment import enroll_from_clips
        path = rt.store.path(rt.user.id, "gesture_protos.npz")
        try:
            info = enroll_from_clips(rt.recognizer, rt.user.id, path)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        rt._load_user_gestures(rt.user.id)                # noqa: SLF001
        return info

    # ------------------------------------------------------------------ work order
    @app.post("/api/mode")
    def mode(mode: str = Body(..., embed=True)) -> Dict[str, Any]:
        if mode not in ("demo", "test"):
            raise HTTPException(400, "mode must be demo or test")
        rt.mode = mode
        rt.emit("mode", mode=mode)
        return {"mode": mode}

    @app.post("/api/notes")
    def add_note(text: str = Body(...), part: Optional[str] = Body(None)) -> Dict[str, Any]:
        if part is not None and part not in PARTS:
            raise HTTPException(400, "unknown part")
        rt.work.add_note(part, text, rt.user.name)
        rt.save_job()
        rt.emit("workorder", **rt.work.state())
        return {"ok": True}

    @app.post("/api/workorder/reset")
    def reset_workorder() -> Dict[str, Any]:
        """Setup-screen reset (between rehearsals). The in-scene 'reset' command is operator-only."""
        rt.work.reset_state()
        rt.save_job()
        rt.proactive.reset()
        rt.assistant.reset()
        rt.forget_visitor()                  # the last person's reminders and "it" go too
        rt.emit("workorder", **rt.work.state())
        return {"ok": True}

    # ------------------------------------------------------------------ conflict trials (test mode)
    @app.post("/api/trials/start")
    def trials_start(config: Dict[str, Any] = Body(default_factory=dict)) -> Dict[str, Any]:
        from canvas_app.trials.runner import TrialRunner, TrialConfig
        old = trials_ref.get("runner")
        if old is not None:
            old.stop()
        runner = TrialRunner(rt, TrialConfig(**config))
        trials_ref["runner"] = runner
        runner.start()
        return runner.status()

    @app.post("/api/trials/stop")
    def trials_stop() -> Dict[str, Any]:
        tr = trials_ref.get("runner")
        if tr is not None:
            tr.stop()
        return {"ok": True}

    @app.get("/api/trials/status")
    def trials_status() -> Dict[str, Any]:
        tr = trials_ref.get("runner")
        return tr.status() if tr is not None else {"running": False}

    # ------------------------------------------------------------------ front end
    if (WEB_DIST / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(WEB_DIST), html=True), name="web")
    else:
        @app.get("/", response_class=HTMLResponse)
        def placeholder() -> str:
            rows = "".join(f"<tr><td>{k}</td><td>{v['status']}</td><td>{v['detail']}</td></tr>"
                           for k, v in rt.preflight.items())
            return ("<html><body style='font-family:system-ui;background:#0b0f14;color:#dfe7ef;padding:24px'>"
                    "<h2>Backend running. Front end not built yet (web/dist).</h2>"
                    "<img src='/video.mjpg' style='width:480px;border-radius:16px'>"
                    f"<table cellpadding=6>{rows}</table><p>Refresh to update.</p></body></html>")

    return app


def render_report(rep: Dict[str, Any]) -> str:
    """Printable maintenance report (the browser's Print -> PDF makes the PDF)."""
    from html import escape as e
    faults = "".join(
        f"<tr><td>{e(f['name'])}</td><td>{e(f['title'])}</td><td class='{f['severity']}'>{e(f['severity'])}</td>"
        f"<td>{'Done' if f['done'] else f'Step {f['step'] + 1}/{len(f['steps'])}'}</td></tr>" for f in rep["faults"])
    signs = "".join(f"<li>{e(s['t'])}: {e(s['fault'])} on {e(PARTS[s['part']].name)}, signed by "
                    f"<b>{e(s['user'])}</b></li>" for s in rep["signoffs"]) or "<li>None yet</li>"
    notes = "".join(f"<li>{e(n['t'])} {e(n['user'])}: {e(n['text'])}"
                    f"{' (' + e(PARTS[n['part']].name) + ')' if n.get('part') in PARTS else ''}</li>"
                    for n in rep["notes"]) or "<li>None</li>"
    acts = "".join(f"<tr><td>{e(a['t'])}</td><td>{e(a['user'])}</td><td>{e(a['command'])}</td>"
                   f"<td>{e(PARTS[a['part']].name) if a.get('part') in PARTS else ''}</td><td>{e(a['message'])}</td></tr>"
                   for a in rep["actions"])
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{e(rep['title'])}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:900px;margin:32px auto;color:#111}}
table{{border-collapse:collapse;width:100%;margin:8px 0 20px}}td,th{{border-bottom:1px solid #ddd;padding:6px;text-align:left;font-size:14px}}
.high{{color:#b00020;font-weight:600}}.medium{{color:#b36b00}}.low{{color:#2e7d32}}small{{color:#666}}</style></head><body>
<h1>{e(rep['title'])}</h1><p>{e(rep['engine']['model'])} &middot; serial {e(rep['engine']['serial'])}<br>
Started {e(rep['started'])} &middot; generated {e(rep['generated'])}</p>
<h3>Findings</h3><table><tr><th>Part</th><th>Fault</th><th>Severity</th><th>Status</th></tr>{faults}</table>
<h3>Sign-offs</h3><ul>{signs}</ul><h3>Notes</h3><ul>{notes}</ul>
<h3>Audit trail</h3><table><tr><th>Time</th><th>User</th><th>Command</th><th>Part</th><th>Result</th></tr>{acts}</table>
<p><small>{e(rep['disclaimer'])}</small></p></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-camera", action="store_true")
    ap.add_argument("--no-speech", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--no-whisper", action="store_true")
    ap.add_argument("--whisper-model", default="large-v3-turbo")
    ap.add_argument("--gesture-model", default=None)
    ap.add_argument("--no-faceid", action="store_true")
    ap.add_argument("--no-cloud", action="store_true",
                    help="Nova uses only the local model (no Claude in the cloud, nothing leaves the laptop)")
    ap.add_argument("--always-listening", action="store_true",
                    help="act on all speech, not only after \"Hey Nova\" (old behaviour)")
    ap.add_argument("--no-learning", action="store_true",
                    help="do not learn from use (no gesture clips, outcomes or misheard words are kept)")
    ap.add_argument("--fresh-job", action="store_true",
                    help="start a new work order instead of resuming the saved one (data/workorder.json)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    opts = RuntimeOptions(camera=not args.no_camera, speech=not args.no_speech, use_llm=not args.no_llm,
                          use_whisper=not args.no_whisper, whisper_model=args.whisper_model,
                          gesture_model=args.gesture_model, face_id=not args.no_faceid,
                          wake_word=not args.always_listening, cloud=not args.no_cloud,
                          learning=not args.no_learning)
    job = Path(__file__).resolve().parents[2] / "data" / "workorder.json"
    if args.fresh_job and job.is_file():
        job.unlink()
    opts.job_file = job
    import uvicorn
    print(f"\n  Open http://{args.host}:{args.port}  in Chrome or Edge\n")
    uvicorn.run(create_app(opts), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
