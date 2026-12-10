import { useEffect, useMemo, useRef } from "react";
import { useStore } from "../lib/store";
import { partName } from "../lib/names";
import { labelPositions } from "../scene/labels";

const EMPTY_ARR: never[] = [];
const EMPTY_OBJ: Record<string, never> = {};

/* ------------------------------------------------------------------ AR callouts
   A leader line + glass tag for each open fault and the selected part, glued to the 3-D position
   (positions come from the scene's projector every frame; DOM is moved directly, no re-render). */
export function Callouts() {
  const faults = useStore((s) => s.work?.faults ?? EMPTY_ARR);
  const selected = useStore((s) => s.work?.selected ?? null);
  const status = useStore((s) => s.work?.status ?? EMPTY_OBJ);
  const show = useStore((s) => s.ui.labels && s.ui.screen === "main");
  const items = useMemo(() => {
    const out: { id: string; title: string; sub: string; tone: string }[] = [];
    for (const f of faults) {
      if (f.done) continue;
      out.push({ id: f.part, title: f.name, sub: f.title, tone: "fault" });
    }
    if (selected && !out.some((o) => o.id === selected)) {
      out.push({ id: selected, title: partName(selected), sub: (status[selected] ?? "ok").replace("_", " "), tone: "accent" });
    }
    return out;
  }, [faults, selected, status]);
  const refs = useRef(new Map<string, HTMLDivElement>());

  useEffect(() => {
    labelPositions.ids = items.map((i) => i.id);
    let raf = 0, frame = 0, lo = 0, hi = window.innerWidth;
    const loop = () => {
      // only inside the free stage between the side panels (refreshed twice a second)
      if (frame++ % 30 === 0) {
        lo = document.querySelector(".col-left")?.getBoundingClientRect().right ?? 0;
        hi = (document.querySelector(".col-right")?.getBoundingClientRect().left ?? window.innerWidth) - 190;
      }
      for (const it of items) {
        const el = refs.current.get(it.id);
        const p = labelPositions.at.get(it.id);
        if (!el) continue;
        if (!p || !p.visible || p.x < lo + 8 || p.x > hi) { el.style.opacity = "0"; continue; }
        el.style.opacity = "1";
        el.style.transform = `translate3d(${p.x}px, ${p.y}px, 0)`;
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [items]);

  if (!show) return null;
  return (
    <div className="callouts">
      {items.map((it) => (
        <div key={it.id} className={`callout tone-${it.tone} ${it.id === selected ? "sel" : ""}`}
          ref={(el) => { if (el) refs.current.set(it.id, el); else refs.current.delete(it.id); }}>
          <span className="callout-dot" />
          <svg className="callout-line" width="64" height="44"><path d="M0 44 L28 8 L64 8" /></svg>
          <div className="callout-tag glass">
            <div className="callout-title">{it.title}</div>
            <div className="callout-sub">{it.sub}</div>
          </div>
        </div>
      ))}
    </div>
  );
}

/* ------------------------------------------------------------------ hand cursor + gaze reticle */
export function Pointers() {
  const hand = useRef<HTMLDivElement>(null);
  const hand2 = useRef<HTMLDivElement>(null);
  const gaze = useRef<HTMLDivElement>(null);
  useEffect(() => {
    let raf = 0;
    const sm = { h: [[0.5, 0.5], [0.5, 0.5]] as number[][], g: [0.5, 0.5] };
    const loop = () => {
      const live = useStore.getState().live;
      const W = window.innerWidth, H = window.innerHeight;
      const els = [hand.current, hand2.current];
      const hands = live?.hands ?? [];
      els.forEach((el, i) => {
        if (!el) return;
        const h = hands[i];
        if (!h) { el.style.opacity = "0"; return; }
        const s = sm.h[i];
        s[0] += (h.cursor[0] - s[0]) * 0.45;
        s[1] += (h.cursor[1] - s[1]) * 0.45;
        el.style.opacity = h.pointing ? "1" : "0.45";
        el.classList.toggle("pointing", h.pointing);
        el.style.transform = `translate3d(${s[0] * W}px, ${s[1] * H}px, 0)`;
      });
      const g = gaze.current;
      if (g) {
        if (live?.gaze && live.user?.has_gaze !== false) {
          sm.g[0] += (live.gaze[0] - sm.g[0]) * 0.2;
          sm.g[1] += (live.gaze[1] - sm.g[1]) * 0.2;
          const sig = live.gaze_sigma ?? [0.05, 0.05];
          g.style.opacity = "1";
          g.style.width = `${Math.max(36, sig[0] * W * 2)}px`;
          g.style.height = `${Math.max(36, sig[1] * H * 2)}px`;
          g.style.transform = `translate3d(${sm.g[0] * W}px, ${sm.g[1] * H}px, 0) translate(-50%, -50%)`;
        } else g.style.opacity = "0";
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, []);
  return (
    <div className="pointers">
      <div ref={gaze} className="gaze-reticle" />
      <div ref={hand} className="hand-cursor"><i /></div>
      <div ref={hand2} className="hand-cursor"><i /></div>
    </div>
  );
}
