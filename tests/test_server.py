"""Server smoke test: REST + WebSocket with camera and speech off."""
import json
import time

from fastapi.testclient import TestClient

from canvas_app.server.app import create_app
from canvas_app.server.runtime import RuntimeOptions


def test_rest_and_websocket(tmp_path, monkeypatch):
    import canvas_app.core.profiles as profiles
    monkeypatch.setattr(profiles, "PROFILE_DIR", tmp_path / "profiles")
    app = create_app(RuntimeOptions(camera=False, speech=False, log=False))
    with TestClient(app) as c:
        assert c.get("/api/health").json()["ok"]
        cat = c.get("/api/catalog").json()
        assert any(p["id"] == "blade_7" for p in cat["parts"])
        assert "TF-1" in cat["engine"]["model"]
        assert c.get("/api/preflight").json()["engine"]["status"] == "ok"
        assert "Maintenance report" in c.get("/api/report.html").text
        assert c.post("/api/mode", json={"mode": "bogus"}).status_code == 400
        assert c.post("/api/calibrate/start").status_code == 400          # camera is off

        with c.websocket_connect("/ws") as ws:
            hello = json.loads(ws.receive_text())
            assert hello["type"] == "hello" and hello["workorder"]["faults"]
            ws.send_text(json.dumps({"type": "text", "text": "inspect fan blade 7"}))
            action = None
            t0 = time.time()
            while time.time() - t0 < 5 and action is None:
                msg = json.loads(ws.receive_text())
                if msg["type"] == "event" and msg["event"]["type"] == "action":
                    action = msg["event"]
            assert action is not None and action["target"] == "blade_7" and action["ok"]

        rep = c.get("/api/report").json()
        assert rep["actions"] and rep["actions"][0]["command"] == "inspect"


def test_setup_screen_reset_forgets_the_last_visitor(tmp_path, monkeypatch):
    import canvas_app.core.profiles as profiles
    monkeypatch.setattr(profiles, "PROFILE_DIR", tmp_path / "profiles")
    app = create_app(RuntimeOptions(camera=False, speech=False, log=False))
    rt = app.state.rt
    with TestClient(app) as c:
        rt.set_reminder(10, "call the shift lead", time.perf_counter())
        rt._last_part = ("blade_7", time.perf_counter())
        assert c.post("/api/workorder/reset", json={}).json()["ok"]
        assert rt._reminders == [] and rt._last_part[0] is None
