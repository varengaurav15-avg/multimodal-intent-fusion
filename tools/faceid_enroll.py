"""Face ID setup from a console window, until the web front end exists.

Talks to the running server (http://127.0.0.1:8765): starts enrolment, shows the live hint and
the 5 pose bars, then the liveness check (blink + head turn), retrying it up to 3 times.
Watch yourself in the browser tab with the camera picture while you follow the hints.

    .venv\\Scripts\\python tools\\faceid_enroll.py --name Varun --role operator
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import urllib.error
import urllib.request

import websockets

BASE = "http://127.0.0.1:8765"
POSE_HELP = {"front": "look straight", "left": "turn a little left", "right": "turn a little right",
             "up": "tilt chin up", "down": "tilt chin down"}


def api(path: str, body: dict | None = None, timeout: float = 5.0):
    req = urllib.request.Request(BASE + path, method="POST" if body is not None else "GET",
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_for_server(limit_s: float = 180.0) -> None:
    print("Waiting for the server and camera to be ready", end="", flush=True)
    t0 = time.time()
    while time.time() - t0 < limit_s:
        try:
            pf = api("/api/preflight")
            if pf.get("camera", {}).get("status") == "ok" and pf.get("face_id", {}).get("status") == "ok":
                print(" ready.")
                return
        except (urllib.error.URLError, OSError, ValueError):
            pass
        print(".", end="", flush=True)
        time.sleep(2)
    sys.exit("\nServer not ready after 3 minutes. Check server_log.txt.")


def bar(frac: float, width: int = 20) -> str:
    n = int(round(max(0.0, min(1.0, frac)) * width))
    return "#" * n + "-" * (width - n)


def screen(lines) -> None:
    sys.stdout.write("\033[H\033[J" + "\n".join(lines) + "\n")
    sys.stdout.flush()


async def run(name: str, role: str) -> int:
    async with websockets.connect("ws://127.0.0.1:8765/ws", max_size=None) as ws:
        await ws.recv()                                    # hello
        api("/api/faceid/enroll", {"name": name, "role": role})
        phase, message, retries = "enroll", "", 0
        state: dict = {}
        last_draw = 0.0
        while True:
            msg = json.loads(await ws.recv())
            if msg.get("type") == "state":
                state = msg["state"]
            elif msg.get("type") == "event":
                ev = msg["event"]
                kind, st = ev.get("type"), ev.get("state")
                if kind == "enroll" and st == "done":
                    phase, message = "liveness", f"Face saved (consistency {ev.get('consistency')})."
                elif kind == "enroll" and st in ("failed", "cancelled"):
                    screen(["", f"  Enrolment stopped: {ev.get('message', st)}", ""])
                    return 1
                elif kind == "liveness" and st == "passed":
                    user = api("/api/state").get("user", {})
                    screen(["", "  ============================================",
                            f"   DONE. Signed in as {user.get('name')} ({user.get('role')})",
                            f"   verified operator: {user.get('verified')}",
                            "  ============================================", "",
                            "  You can close this window."])
                    return 0
                elif kind == "liveness" and st == "failed":
                    retries += 1
                    if retries > 3:
                        screen(["", "  Liveness failed 3 times. Your face IS saved; run this again",
                                "  later (or the UI will ask) to do the blink + turn check."])
                        return 2
                    message = f"Liveness try {retries} missed. Again in 2 s: watch the prompt."
                    await asyncio.sleep(2)
                    api("/api/faceid/verify", {})
            now = time.time()
            if now - last_draw < 0.2:
                continue
            last_draw = now
            face = (state.get("face") or {}).get("present")
            lines = ["", f"  FACE ID SETUP for {name} ({role})", "  " + "-" * 44,
                     f"  face seen by camera: {'YES' if face else 'NO  <- move into view, light on your face'}", ""]
            if phase == "enroll":
                en = state.get("enroll") or {}
                prog = en.get("progress") or {}
                lines.append(f"  >>> {(en.get('hint') or 'Look straight at the camera').upper()} <<<")
                lines.append("")
                for pose, frac in prog.items():
                    tick = "done" if frac >= 1 else POSE_HELP.get(pose, "")
                    lines.append(f"  {pose:6s} [{bar(frac)}]  {tick}")
                lines += ["", "  Move your head SLOWLY: straight, left, right, up, down.",
                          "  Small moves (about 15 degrees). Keep your eyes on the screen."]
            else:
                lv = state.get("liveness") or {}
                lines.append(f"  {message}")
                lines.append("")
                lines.append(f"  LIVENESS CHECK >>> {(lv.get('prompt') or 'starting...').upper()} <<<")
                lines += ["", "  Blink: close both eyes fully for a moment, then open.",
                          "  Turn: turn your head to one side, then back to the middle.",
                          "  You have 6 seconds per step."]
            screen(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name")
    p.add_argument("--role", default="operator", choices=["operator", "technician"])
    a = p.parse_args()
    os.system("")   # constant empty command, no input: the known trick that turns on cursor codes in Windows consoles
    name = a.name or input("Your name: ").strip() or "Operator"
    wait_for_server()
    existing = [pr for pr in api("/api/profiles") if str(pr.get("name", "")).lower() == name.lower()]
    if existing:
        print(f"'{name}' is already enrolled (id {existing[0].get('id')}). Delete it first to redo.")
        sys.exit(0)
    input(f"\nSit about an arm's length from the camera, face lit from the front.\n"
          f"Press Enter to start Face ID setup for {name}...")
    try:
        sys.exit(asyncio.run(run(name, a.role)))
    except (OSError, websockets.WebSocketException) as exc:
        sys.exit(f"Lost the server connection: {exc}")


if __name__ == "__main__":
    main()
