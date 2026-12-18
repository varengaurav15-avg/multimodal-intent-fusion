import { onEvent, pushToast, send, useStore } from "./store";

/* Pinch = tap (the backend sends `tap` with where the cursor was when the pinch started).
   1. A button marked data-hand-tap under that point (action chips, Yes / No) is pressed.
   2. Otherwise the part under the cursor (or the locked part) is selected: its card opens.
   3. Nothing there: a hint, never silence. */
export function initHandTap(): void {
  onEvent((ev, replay) => {
    if (replay || ev.type !== "tap") return;
    const st = useStore.getState();
    if (st.ui.screen !== "main") return;
    const now = performance.now();
    const x = typeof ev.x === "number" ? ev.x : null;
    const y = typeof ev.y === "number" ? ev.y : null;
    if (x !== null && y !== null) {
      const hit = document.elementFromPoint(x * window.innerWidth, y * window.innerHeight);
      const btn = hit?.closest<HTMLElement>("[data-hand-tap]");
      if (btn) {
        btn.classList.add("hand-pressed");
        window.setTimeout(() => btn.classList.remove("hand-pressed"), 350);
        btn.click();
        useStore.setState({ gestureTag: { text: `Pinch · ${btn.dataset.handTap || "press"}`, t: now, tap: true } });
        return;
      }
    }
    const part = ev.part ? String(ev.part) : null;
    if (part) {
      send({ type: "command", command: "inspect", target: part, how: "pinch" });
      useStore.setState({ gestureTag: { text: `Pinch · ${String(ev.name ?? "select")}`, t: now, tap: true } });
      return;
    }
    useStore.setState({ gestureTag: { text: "Pinch", t: now, tap: true } });
    pushToast("info", "Point at a part, then pinch to select it.");
  });
}
