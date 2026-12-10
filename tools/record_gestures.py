"""Gesture recording from a console window, until the web front end exists.

For one participant: every gesture x both hands, N good takes each (resumes where it stopped),
then "none" sessions (30 s of natural movement). Each take: instruction, short countdown, GO,
then the server checks the clip (hand visible enough) and saves it under data/clips/<participant>/.
Commands are switched off while recording, so a fist or swipe between takes does nothing.

Keys (between takes):  D = delete the last take   P = pause   S = skip this gesture/hand   Q = quit
    .venv\\Scripts\\python tools\\record_gestures.py --participant gaurav --takes 15
One-minute personal setup for the person signed in with Face ID (what a new user does in the app):
    .venv\\Scripts\\python tools\\record_gestures.py --quick right
"""
from __future__ import annotations

import argparse
import asyncio
import json
import msvcrt
import os
import sys
import time
import urllib.request
from pathlib import Path

import websockets

BASE = "http://127.0.0.1:8765"
CLIPS = Path(__file__).resolve().parents[1] / "data" / "clips"
GESTURES = ["point", "pinch_drag", "swipe_down", "peace", "loop", "swipe_left", "fist", "wave"]
HANDS = ["right", "left"]
NONE_SESSIONS = ["right", "left", "right"]
TIPS = {
    "point": "Index finger out, other fingers curled. Point at the screen, hold still.",
    "pinch_drag": "Pinch thumb + index, drag your hand ~15 cm sideways, open the pinch.",
    "swipe_down": "Open hand, fingers together, one quick flick DOWN. Then rest.",
    "peace": "Index + middle finger up (V), palm to the camera, hold still.",
    "loop": "Index finger draws ONE small circle in the air (size of an orange).",
    "swipe_left": "Open hand, one quick flick to YOUR left. Then rest.",
    "fist": "Close your hand into a fist, hold it.",
    "wave": "Open palm next to your face, wave side to side twice.",
}
NONE_TIPS = ("Move NATURALLY for 30 s with that hand: scratch your head, reach for the mouse,\n"
             "  type, talk with your hands, rest it on the desk. NOT the gestures.")


def api(path, body=None):
    req = urllib.request.Request(BASE + path, method="POST" if body is not None else "GET",
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


def screen(lines):
    sys.stdout.write("\033[H\033[J" + "\n".join(lines) + "\n")
    sys.stdout.flush()


def key():
    if msvcrt.kbhit():
        return msvcrt.getwch().lower()
    return ""


def bar(frac, width=30):
    n = int(round(max(0.0, min(1.0, frac)) * width))
    return "#" * n + "-" * (width - n)


class Session:
    def __init__(self, ws, participant: str, takes: int) -> None:
        self.ws, self.who, self.takes = ws, participant, takes
        self.state: dict = {}
        self.take_event: dict | None = None
        self.counts: dict = {}
        self.last_off = 0.0
        self.total_ok = 0

    async def pump(self, seconds: float) -> None:
        """Read server messages for `seconds` and keep commands switched off."""
        end = time.time() + seconds
        while True:
            left = end - time.time()
            if left <= 0:
                return
            try:
                msg = json.loads(await asyncio.wait_for(self.ws.recv(), timeout=min(left, 0.1)))
            except asyncio.TimeoutError:
                continue
            if msg.get("type") == "state":
                self.state = msg["state"]
            elif msg.get("type") == "event" and msg["event"].get("type") == "take":
                self.take_event = msg["event"]
            if time.time() - self.last_off > 2.0:
                await self.ws.send(json.dumps({"type": "toggle", "on": False}))
                self.last_off = time.time()

    def hand_seen(self, hand: str) -> bool:
        return any(h.get("hand") == hand for h in self.state.get("hands") or [])

    def header(self, title: str, hand: str, done: int, need: int):
        seen = "YES" if self.hand_seen(hand) else "no  <- keep the hand inside the camera picture"
        return ["", f"  RECORDING  participant={self.who}   good takes so far: {self.total_ok}", "  " + "-" * 60,
                f"  {title.upper()}  with your  {hand.upper()} HAND      [{bar(done / need, 15)}] {done}/{need}",
                f"  {hand} hand seen: {seen}", ""]

    async def one_take(self, label: str, hand: str, done: int, need: int, first: bool, tip: str) -> str:
        """Returns 'ok', 'bad', or a key command ('d', 's', 'q')."""
        wait = 3.0 if first else 1.5
        t_end = time.time() + wait
        while time.time() < t_end:
            k = key()
            if k == "p":
                screen(self.header(label, hand, done, need) + ["  PAUSED. Press any key to continue."])
                while not key():
                    await self.pump(0.1)
                t_end = time.time() + wait
            elif k in ("d", "s", "q"):
                return k
            n = int(t_end - time.time()) + 1
            screen(self.header(label, hand, done, need) +
                   [f"  {tip}", "", f"  Get ready...  {n}", "", "  keys: D delete last  P pause  S skip  Q quit"])
            await self.pump(0.1)
        info = api("/api/record/start", {"label": label, "hand": hand, "user": self.who})
        dur, t0, self.take_event = float(info["duration"]), time.time(), None
        while self.take_event is None and time.time() - t0 < dur + 3:
            frac = (time.time() - t0) / dur
            screen(self.header(label, hand, done, need) +
                   [f"  {tip}", "", f"  >>>>>  GO!  <<<<<   [{bar(frac)}]"])
            await self.pump(0.05)
        ev = self.take_event or {"ok": False, "message": "no answer from the server"}
        said = (ev.get("feedback") or {}).get("message") or ev.get("message", "")
        screen(self.header(label, hand, done + (1 if ev.get("ok") else 0), need) +
               [f"  {'OK  ' + said if ev.get('ok') else 'RETRY: ' + ev.get('message', '')}"])
        await self.pump(0.6)
        return "ok" if ev.get("ok") else "bad"

    async def gesture_block(self, label: str, hand: str) -> bool:
        """Record until `takes` good clips exist. False = quit."""
        done = self.counts.get(label, {}).get(hand, 0)
        first = True
        while done < self.takes:
            r = await self.one_take(label, hand, done, self.takes, first, TIPS[label])
            first = False
            if r == "ok":
                done += 1
                self.total_ok += 1
            elif r == "d" and done > 0:
                if api("/api/record/delete_last", {}).get("deleted"):
                    done -= 1
                    self.total_ok -= 1
            elif r == "s":
                return True
            elif r == "q":
                return False
        return True

    async def none_session(self, i: int, hand: str) -> bool:
        screen(["", f"  NONE SESSION {i + 1}/{len(NONE_SESSIONS)} with your {hand.upper()} hand (30 s)",
                "", "  " + NONE_TIPS, "", "  Press ENTER to start, S to skip, Q to quit."])
        while True:
            k = key()
            if k in ("\r", "\n"):
                break
            if k in ("s", "q"):
                return k == "s"
            await self.pump(0.1)
        info = api("/api/record/start", {"label": "none", "hand": hand, "user": self.who})
        dur, t0, self.take_event = float(info["duration"]), time.time(), None
        while self.take_event is None and time.time() - t0 < dur + 4:
            screen(["", f"  NONE SESSION with your {hand.upper()} hand: move naturally",
                    f"  [{bar((time.time() - t0) / dur)}]  {max(0, int(dur - (time.time() - t0)))} s left",
                    f"  {hand} hand seen: {'YES' if self.hand_seen(hand) else 'no'}"])
            await self.pump(0.1)
        ev = self.take_event or {"ok": False, "message": "no answer"}
        screen(["", f"  {ev.get('message')}"])
        await self.pump(1.5)
        return True


async def run(participant: str, takes: int, only: list[str] | None, quick_hand: str | None = None) -> None:
    gestures, hands = (only or GESTURES), HANDS
    if quick_hand:                       # the in-app one-minute setup: 2 takes, one hand, no 'none'
        plan = api(f"/api/setup/plan?hand={quick_hand}")
        gestures, hands, takes = [s["label"] for s in plan["steps"]], [quick_hand], plan["steps"][0]["takes"]
    async with websockets.connect("ws://127.0.0.1:8765/ws", max_size=None) as ws:
        await ws.recv()                                     # hello
        s = Session(ws, participant, takes)
        root = CLIPS / participant           # resume: clips are saved as <stamp>_<hand>.npz
        s.counts = {lab: {h: len(list((root / lab).glob(f"*_{h}.npz"))) for h in HANDS} for lab in GESTURES}
        try:
            for label in gestures:
                for hand in hands:
                    if not await s.gesture_block(label, hand):
                        return
            if quick_hand:
                try:
                    res = api("/api/gestures/enroll", {})
                    msg = res.get("message") or "Your gestures are personalised: " + ", ".join(res.get("classes", []))
                except OSError as exc:
                    msg = f"Takes saved; personalising failed ({exc})"
                screen(["", f"  QUICK SETUP DONE for {participant}.", f"  {msg}", ""])
                return
            if not only:
                for i, hand in enumerate(NONE_SESSIONS):
                    if not await s.none_session(i, hand):
                        return
            screen(["", f"  ALL DONE for {participant}. {s.total_ok} good takes this time. Thank you!", ""])
        finally:
            await ws.send(json.dumps({"type": "toggle", "on": True}))
            await asyncio.sleep(0.2)
            totals = api("/api/record/info")["counts"].get(participant, {})
            print("\n  Clips saved for", participant + ":", ", ".join(f"{k} {v}" for k, v in sorted(totals.items())))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--participant", help="short id, e.g. gaurav or p02 (each person a different id!)")
    p.add_argument("--takes", type=int, default=15, help="good takes per gesture per hand (min 10)")
    p.add_argument("--only", nargs="*", choices=GESTURES, help="record just these gestures")
    p.add_argument("--quick", choices=HANDS, default=None,
                   help="one-minute personal setup for the signed-in user with this hand (2 takes per gesture)")
    a = p.parse_args()
    os.system("")   # constant empty command, no input: the known trick that turns on cursor codes in Windows consoles
    try:
        state = api("/api/state")
    except OSError:
        sys.exit("Server not running. Start run_server.bat first.")
    if a.quick:
        who = (state.get("user") or {}).get("id", "guest")
        if who == "guest":
            sys.exit("Sign in with Face ID first (tools\\faceid_enroll.bat), then run the quick setup.")
        print(f"\n  Quick setup for '{who}' with the {a.quick.upper()} hand: 8 gestures x 2 takes, about a minute.")
    else:
        who = (a.participant or input("Participant id (e.g. gaurav, p02, p03): ")).strip().lower().replace(" ", "_")
        if not who:
            sys.exit("A participant id is needed.")
        print(f"\n  Participant '{who}': 8 gestures x 2 hands x {a.takes} takes, then 3 x 30 s 'none'.")
        print("  About 20 minutes.")
    print("  Sit so your hands AND face are in the camera picture.")
    input("  Press Enter to begin...")
    try:
        asyncio.run(run(who, a.takes, a.only, a.quick))
    except (OSError, websockets.WebSocketException) as exc:
        sys.exit(f"Lost the server connection: {exc}")


if __name__ == "__main__":
    main()
