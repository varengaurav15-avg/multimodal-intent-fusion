import { useCallback, useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { ArrowRight, Check, ChevronRight, Hand, Sparkles, Trash2, X } from "lucide-react";
import { api, onEvent, pushToast, useStore } from "../lib/store";
import { GESTURE_NAMES } from "../lib/names";
import { HandDemo } from "./HandDemo";

/* ================================================================== "New here?" sheet */
export function NewFaceSheet() {
  const [open, setOpen] = useState(false);
  const screen = useStore((s) => s.ui.screen);
  const setUi = useStore((s) => s.setUi);
  useEffect(() => onEvent((ev, replay) => {
    if (!replay && ev.type === "new_face") setOpen(true);
  }), []);
  useEffect(() => {
    if (!open) return;
    const t = window.setTimeout(() => setOpen(false), 20000);        // never nags: fades away by itself
    return () => window.clearTimeout(t);
  }, [open]);
  const visible = open && (screen === "main" || screen === "start");
  return (
    <AnimatePresence>
      {visible && (
        <motion.div className="glass strong newface" initial={{ opacity: 0, y: -20, scale: 0.96 }} animate={{ opacity: 1, y: 0, scale: 1 }}
          exit={{ opacity: 0, y: -14, scale: 0.97 }} transition={{ type: "spring", stiffness: 360, damping: 30 }}>
          <span className="newface-icon"><Sparkles size={18} /></span>
          <div className="newface-text">
            <div className="title">New here?</div>
            <div className="sub">Set up in about a minute so it recognises you and your gestures.</div>
          </div>
          <div className="newface-btns">
            <button className="btn ghost" onClick={async () => { setOpen(false); await api("user/guest", {}); setUi({ screen: "main" }); }}>Continue as guest</button>
            <button className="btn primary" onClick={() => { setOpen(false); setUi({ screen: "faceid", onboarding: true }); }}>Set up</button>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}

/* ================================================================== take engine (shared) */
interface Take { ok: boolean; message: string; label: string; feedback?: { message?: string; match?: boolean | null } }

function useTakes() {
  const [last, setLast] = useState<Take | null>(null);
  const waiter = useRef<((t: Take) => void) | null>(null);
  useEffect(() => onEvent((ev, replay) => {
    if (replay || ev.type !== "take") return;
    const t = ev as unknown as Take;
    setLast(t);
    waiter.current?.(t);
    waiter.current = null;
  }), []);
  const record = useCallback(async (label: string, hand: string): Promise<Take | null> => {
    const r = await api("record/start", { label, hand });
    if (!r) return null;
    return new Promise<Take | null>((res) => {
      waiter.current = res;
      window.setTimeout(() => { if (waiter.current === res) { waiter.current = null; res(null); } }, 40000);
    });
  }, []);
  return { last, record };
}

function Countdown({ n }: { n: number }) {
  return (
    <AnimatePresence mode="popLayout">
      <motion.div key={n} className="count-n" initial={{ scale: 1.6, opacity: 0 }} animate={{ scale: 1, opacity: 1 }}
        exit={{ scale: 0.6, opacity: 0 }} transition={{ type: "spring", stiffness: 400, damping: 24 }}>
        {n > 0 ? n : "Go"}
      </motion.div>
    </AnimatePresence>
  );
}

function RecBar() {
  const rec = useStore((s) => s.live?.recording ?? null);
  const f = rec ? Math.min(1, rec.elapsed / Math.max(0.1, rec.duration)) : 0;
  return <div className="bar recbar"><i style={{ width: `${f * 100}%`, transition: "width 0.1s linear" }} /></div>;
}

const sleep = (ms: number) => new Promise((r) => window.setTimeout(r, ms));

/* ================================================================== one-minute tutorial */
interface PlanStep { label: string; name: string; takes: number; hand: string; seconds: number; instruction: string }

export function GestureTutorial() {
  const setUi = useStore((s) => s.setUi);
  const user = useStore((s) => s.live?.user);
  const [hand, setHand] = useState<string | null>(null);
  const [plan, setPlan] = useState<PlanStep[]>([]);
  const [idx, setIdx] = useState(0);
  const [take, setTake] = useState(0);
  const [phase, setPhase] = useState<"demo" | "count" | "rec" | "fb" | "finish">("demo");
  const [count, setCount] = useState(3);
  const [fb, setFb] = useState("");
  const skipRef = useRef(false);
  const { record } = useTakes();

  useEffect(() => {
    if (!hand) return;
    api<{ steps: PlanStep[] }>(`setup/plan?hand=${hand}`).then((p) => { if (p) setPlan(p.steps); else finish(); });
  }, [hand]);

  // drive the flow: demo (2.4 s) → 3-2-1 → record → friendly feedback → next take / gesture
  useEffect(() => {
    if (!plan.length || phase !== "demo") return;
    let cancelled = false;
    skipRef.current = false;
    (async () => {
      await sleep(take === 0 ? 2600 : 900);
      for (let n = 3; n >= 0; n--) {
        if (cancelled || skipRef.current) return;
        setPhase("count"); setCount(n);
        await sleep(n ? 650 : 350);
      }
      if (cancelled || skipRef.current) return;
      setPhase("rec");
      const t = await record(plan[idx].label, hand!);
      if (cancelled || skipRef.current) return;
      setFb(t?.feedback?.message || t?.message || "Got it.");
      setPhase("fb");
      await sleep(1300);
      if (cancelled || skipRef.current) return;
      next(take + 1 >= plan[idx].takes);
    })();
    return () => { cancelled = true; };
  }, [plan, idx, take, phase === "demo"]);

  const next = (gestureDone: boolean) => {
    if (!gestureDone) { setTake(take + 1); setPhase("demo"); return; }
    if (idx + 1 >= plan.length) { finish(); return; }
    setIdx(idx + 1); setTake(0); setPhase("demo");
  };
  const skipGesture = async () => {
    skipRef.current = true;
    await api("record/cancel", {});
    next(true);
  };
  const finish = async () => {
    skipRef.current = true;
    setPhase("finish");
    await api("record/cancel", {});
    await api("gestures/enroll", {});
  };

  if (!hand) {
    return (
      <motion.div className="screen tutorial" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
        <div className="glass strong tut-card">
          <div className="eyebrow">Gestures · about a minute</div>
          <div className="title-l">Which hand will you use?</div>
          <div className="sub">You'll see each gesture, then do it twice. Any take counts: it learns your style.</div>
          <div className="hand-pick">
            <button className="hand-opt" onClick={() => setHand("left")}><HandDemo gesture="none" hand="left" size={120} /><span>Left</span></button>
            <button className="hand-opt" onClick={() => setHand("right")}><HandDemo gesture="none" hand="right" size={120} /><span>Right</span></button>
          </div>
          <button className="btn ghost" onClick={() => setUi({ screen: "main", onboarding: false })}>Skip for now</button>
        </div>
      </motion.div>
    );
  }

  const step = plan[idx];
  return (
    <motion.div className="screen tutorial" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
      {phase === "finish" ? (
        <motion.div className="glass strong tut-card done" initial={{ scale: 0.95, opacity: 0 }} animate={{ scale: 1, opacity: 1 }}>
          <motion.span className="done-check" initial={{ scale: 0 }} animate={{ scale: 1 }} transition={{ type: "spring", stiffness: 300, damping: 15, delay: 0.1 }}>
            <Check size={40} strokeWidth={2.5} />
          </motion.span>
          <div className="title-l">You're all set{user && user.id !== "guest" ? `, ${user.name}` : ""}</div>
          <div className="sub">Wave to switch it on, then speak, point or look.</div>
          <button className="btn primary lg" onClick={() => setUi({ screen: "main", onboarding: false })}>Start working <ArrowRight size={16} /></button>
        </motion.div>
      ) : step ? (
        <div className="glass strong tut-card">
          <div className="tut-dots">
            {plan.map((p, i) => <span key={p.label} className={i < idx ? "done" : i === idx ? "cur" : ""} />)}
          </div>
          <div className="tut-demo">
            <HandDemo gesture={step.label} hand={hand} size={240} />
            {phase === "count" && <div className="tut-count"><Countdown n={count} /></div>}
            {phase === "rec" && <div className="tut-rec"><span className="rec-dot" /> Now</div>}
          </div>
          <div className="title-l">{step.name || GESTURE_NAMES[step.label]}</div>
          <div className="sub tut-instr">{step.instruction}</div>
          <div className="tut-status">
            {phase === "rec" ? <RecBar /> : phase === "fb" ? (
              <motion.div className="tut-fb" initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }}><Sparkles size={14} /> {fb}</motion.div>
            ) : <span className="tiny">Take {take + 1} of {step.takes}</span>}
          </div>
          <div className="tut-foot">
            <button className="btn ghost" onClick={finish}><X size={15} /> Skip setup</button>
            <button className="btn ghost" onClick={skipGesture}>Skip gesture <ChevronRight size={15} /></button>
          </div>
        </div>
      ) : (
        <div className="glass strong tut-card"><div className="sub">Preparing…</div></div>
      )}
    </motion.div>
  );
}

/* ================================================================== volunteer recording */
const LABELS = ["point", "pinch_drag", "swipe_down", "peace", "loop", "swipe_left", "fist", "wave", "none"];

export function RecordScreen() {
  const setUi = useStore((s) => s.setUi);
  const user = useStore((s) => s.live?.user);
  const [label, setLabel] = useState("point");
  const [hand, setHand] = useState("right");
  const [counts, setCounts] = useState<Record<string, number>>({});
  const [busy, setBusy] = useState<"idle" | "count" | "rec">("idle");
  const [n, setN] = useState(3);
  const { last, record } = useTakes();

  const refresh = useCallback(async () => {
    const info = await api<{ counts: Record<string, unknown> }>("record/info");
    if (!info) return;
    // counts may be nested per user/hand: flatten to label → total
    const flat: Record<string, number> = {};
    const walk = (o: unknown, key?: string) => {
      if (typeof o === "number" && key) flat[key] = (flat[key] ?? 0) + o;
      else if (o && typeof o === "object") for (const [k, v] of Object.entries(o)) walk(v, LABELS.includes(k) ? k : key);
    };
    walk(info.counts);
    setCounts(flat);
  }, []);
  useEffect(() => { refresh(); }, [refresh]);

  const go = async () => {
    if (busy !== "idle") return;
    for (let k = 3; k >= 0; k--) { setBusy("count"); setN(k); await sleep(k ? 650 : 300); }
    setBusy("rec");
    const t = await record(label, hand);
    setBusy("idle");
    if (t) pushToast(t.ok ? "info" : "warn", t.message || (t.ok ? "Saved." : "Not saved."));
    refresh();
  };
  const del = async () => { const r = await api<{ deleted: unknown }>("record/delete_last", {}); if (r) { pushToast("info", "Last take deleted."); refresh(); } };

  return (
    <motion.div className="screen record" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
      <div className="glass strong rec-card">
        <header className="rec-head">
          <div>
            <div className="eyebrow">Data collection · {user?.id === "guest" ? "guest (sign in first for your own id)" : user?.name}</div>
            <div className="title-l">Record gestures</div>
          </div>
          <button className="icon-btn" onClick={() => setUi({ screen: "start" })}><X size={16} /></button>
        </header>
        <div className="rec-body">
          <div className="rec-list">
            {LABELS.map((l) => (
              <button key={l} className={`rec-item ${l === label ? "on" : ""}`} onClick={() => setLabel(l)}>
                <span>{GESTURE_NAMES[l]}</span><span className="mono tiny">{counts[l] ?? 0}</span>
              </button>
            ))}
          </div>
          <div className="rec-main">
            <div className="tut-demo">
              <HandDemo gesture={label} hand={hand} size={230} />
              {busy === "count" && <div className="tut-count"><Countdown n={n} /></div>}
              {busy === "rec" && <div className="tut-rec"><span className="rec-dot" /> Recording</div>}
            </div>
            {busy === "rec" ? <RecBar /> : <div className="tiny">{last ? last.message : label === "none" ? "Move naturally for 30 s: reach, scratch, talk with your hands." : "Vary distance and posture between takes."}</div>}
            <div className="seg rec-hand">
              {["left", "right"].map((h) => <button key={h} className={hand === h ? "on" : ""} onClick={() => setHand(h)}>
                {hand === h && <span className="seg-bg" />}<Hand size={12} /> {h}</button>)}
            </div>
            <div className="rec-btns">
              <button className="btn ghost" onClick={del} disabled={busy !== "idle"}><Trash2 size={15} /> Delete last</button>
              <button className="btn primary lg" onClick={go} disabled={busy !== "idle"}>Record take</button>
            </div>
          </div>
        </div>
      </div>
    </motion.div>
  );
}
