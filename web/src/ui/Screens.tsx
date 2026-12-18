import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import {
  ArrowRight, Check, CircleAlert, Crosshair, Eye, FlaskConical, Hand, Loader2, Mic, RotateCcw, ScanFace, User, Waves,
} from "lucide-react";
import { api, onEvent, pushToast, useStore } from "../lib/store";
import { PREFLIGHT_LABEL } from "../lib/names";

const sheet = {
  initial: { opacity: 0, y: 24, scale: 0.98, filter: "blur(8px)" },
  animate: { opacity: 1, y: 0, scale: 1, filter: "blur(0px)" },
  exit: { opacity: 0, y: -12, scale: 0.98, filter: "blur(8px)" },
  transition: { type: "spring" as const, stiffness: 300, damping: 32 },
};

/* ================================================================== start */
export function StartScreen() {
  const pre = useStore((s) => s.preflight);
  const user = useStore((s) => s.live?.user);
  const connected = useStore((s) => s.connected);
  const setUi = useStore((s) => s.setUi);
  const known = user && user.id !== "guest";
  const order = ["camera", "hands", "face", "gesture_model", "face_id", "speech", "llm", "engine", "power"];
  const keys = [...order.filter((k) => pre[k]), ...Object.keys(pre).filter((k) => !order.includes(k))];

  const go = async () => {
    if (!known) await api("user/guest", {});
    setUi({ screen: "main" });
  };

  return (
    <motion.div className="screen start" {...sheet}>
      <div className="start-hero">
        <div className="eyebrow">TF-1 demo turbofan · line maintenance</div>
        <h1 className="hero-title">Hands-free service assistant</h1>
        <p className="hero-sub">Speak, point and look. The system works out what you meant, shows its reasoning, and asks when unsure.</p>
      </div>

      <div className="start-grid">
        <div className="glass start-card how">
          <div className="eyebrow">How it works</div>
          <div className="how-row"><span className="how-icon how-nova"><ScanFace size={16} /></span><div><b>Look at the screen and say it</b>. Looking away? Start with “Hey Nova” or tap the orb</div></div>
          <div className="how-row"><span className="how-icon"><Mic size={16} /></span><div><b>“Inspect fan blade seven”</b>, or ask “Hey Nova, what’s wrong?”</div></div>
          <div className="how-row"><span className="how-icon"><Hand size={16} /></span><div><b>Point</b> at a part and hold still to lock it, then say “mark this”</div></div>
          <div className="how-row"><span className="how-icon"><Eye size={16} /></span><div><b>Look</b> at a part: gaze adds evidence</div></div>
          <div className="how-row"><span className="how-icon"><Waves size={16} /></span><div><b>Wave</b> to switch it on when paused</div></div>
        </div>

        <div className="glass start-card status">
          <div className="eyebrow">System check</div>
          <div className="pf-list">
            {!connected && <div className="pf"><Loader2 size={14} className="spin" /><span>Connecting…</span></div>}
            {keys.map((k) => {
              const it = pre[k];
              const st = it.status === "ok" ? "ok" : it.status === "loading" ? "loading" : it.status === "off" ? "off" : "warn";
              return (
                <div key={k} className={`pf pf-${st}`} title={it.detail}>
                  {st === "ok" ? <Check size={14} /> : st === "loading" ? <Loader2 size={14} className="spin" /> : st === "off" ? <span className="pf-offdot" /> : <CircleAlert size={14} />}
                  <span className="pf-name">{PREFLIGHT_LABEL[k] ?? k}</span>
                  <span className="pf-detail">{it.detail}</span>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      <div className="start-actions">
        <button className="btn primary lg" onClick={go} disabled={!connected}>
          {known ? `Continue as ${user!.name}` : "Start as guest"} <ArrowRight size={17} />
        </button>
        <button className="btn lg" onClick={() => setUi({ screen: "faceid", onboarding: false })} disabled={!connected}>
          <ScanFace size={17} /> Set up Face ID
        </button>
      </div>
      {pre.learning?.status === "ok" && (
        <p className="start-note">This system learns from use to get better: hand movements (as points, never video) and spoken commands are kept on this laptop, never sent anywhere.</p>
      )}
      <div className="start-more">
        <button className="btn ghost" onClick={() => setUi({ screen: "calibrate" })}><Crosshair size={15} /> Calibrate gaze</button>
        <button className="btn ghost" onClick={() => setUi({ screen: "test" })}><FlaskConical size={15} /> Test mode</button>
        <button className="btn ghost" onClick={() => setUi({ screen: "record" })}><Hand size={15} /> Record gestures</button>
        <button className="btn ghost" onClick={async () => { if (await api("workorder/reset", {})) pushToast("info", "Work order reset."); }}>
          <RotateCcw size={15} /> Reset work order
        </button>
      </div>
    </motion.div>
  );
}

/* ================================================================== Face ID */
const POSE_ANGLE: Record<string, number> = { up: -90, right: 0, down: 90, left: 180 };

export function FaceIdScreen() {
  const setUi = useStore((s) => s.setUi);
  const onboarding = useStore((s) => s.ui.onboarding);
  const enroll = useStore((s) => s.live?.enroll ?? null);
  const liveness = useStore((s) => s.live?.liveness ?? null);
  const [phase, setPhase] = useState<"name" | "scan" | "live" | "done" | "failed">("name");
  const [name, setName] = useState("");
  const [msg, setMsg] = useState("");
  const [who, setWho] = useState("");

  useEffect(() => onEvent((ev, replay) => {
    if (replay) return;
    if (ev.type === "enroll") {
      if (ev.state === "done") {
        setWho(String(ev.name ?? name));
        if (onboarding) { setPhase("done"); window.setTimeout(() => setUi({ screen: "onboard" }), 1400); }
        else { setPhase("live"); api("faceid/verify", {}); }
      } else if (ev.state === "failed") { setPhase("failed"); setMsg(String(ev.message ?? "That didn't work. Let's try again.")); }
    } else if (ev.type === "liveness") {
      if (ev.state === "passed") { setPhase("done"); window.setTimeout(() => setUi({ screen: "main" }), 1600); }
      else if (ev.state === "failed") { setPhase("failed"); setMsg("We couldn't confirm it's live. Look at the camera and try again."); }
    }
  }), [onboarding, name, setUi]);

  const start = async () => {
    if (!name.trim()) return;
    const r = await api("faceid/enroll", { name: name.trim(), role: "technician" });
    if (r) setPhase("scan");
  };
  const cancel = async () => {
    if (phase === "scan") await api("faceid/cancel", {});
    setUi({ screen: onboarding ? "main" : "start", onboarding: false });
  };

  const prog = enroll?.progress ?? {};
  const front = prog.front ?? 0;
  return (
    <motion.div className="screen faceid" {...sheet}>
      <div className="faceid-stage">
        <div className={`face-ring ${phase}`}>
          <div className="face-cam"><img src="/video.mjpg" alt="" draggable={false} /></div>
          <svg viewBox="0 0 200 200" className="face-arcs">
            <circle cx="100" cy="100" r="92" className="arc-bg" />
            <circle cx="100" cy="100" r="92" className="arc-front" strokeDasharray={2 * Math.PI * 92}
              strokeDashoffset={2 * Math.PI * 92 * (1 - (phase === "scan" ? front : phase === "name" ? 0 : 1))} />
            {Object.entries(POSE_ANGLE).map(([pose, ang]) => {
              const v = phase === "scan" ? prog[pose] ?? 0 : phase === "name" ? 0 : 1;
              const span = 64, r = 98, start = ang - span / 2, end = start + span * Math.max(0.001, v);
              const p = (a: number) => [100 + r * Math.cos((a * Math.PI) / 180), 100 + r * Math.sin((a * Math.PI) / 180)];
              const [x0, y0] = p(start), [x1, y1] = p(end), [xe, ye] = p(start + span);
              return (
                <g key={pose}>
                  <path d={`M${x0} ${y0} A${r} ${r} 0 0 1 ${xe} ${ye}`} className="arc-pose-bg" />
                  <path d={`M${x0} ${y0} A${r} ${r} 0 0 1 ${x1} ${y1}`} className="arc-pose" />
                </g>
              );
            })}
          </svg>
          {phase === "done" && <motion.div className="face-done" initial={{ scale: 0.5, opacity: 0 }} animate={{ scale: 1, opacity: 1 }}
            transition={{ type: "spring", stiffness: 300, damping: 18 }}><Check size={56} strokeWidth={2.5} /></motion.div>}
        </div>

        <div className="faceid-text">
          <AnimatePresence mode="wait">
            <motion.div key={phase + (liveness?.prompt ?? "") + (enroll?.hint ?? "")} initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -6 }} transition={{ duration: 0.25 }}>
              {phase === "name" && <>
                <div className="title-l">{onboarding ? "Let's get you set up" : "Set up Face ID"}</div>
                <div className="sub">Your face is stored on this laptop only, as numbers, never as a photo.</div>
              </>}
              {phase === "scan" && <>
                <div className="title-l">Move your head slowly in a circle</div>
                <div className="sub">{enroll?.hint || "Look at the camera, then up, down, left and right."}</div>
              </>}
              {phase === "live" && <>
                <div className="title-l">{liveness?.prompt ?? "One quick check"}</div>
                <div className="sub">Confirms a real person is in front of the camera.</div>
              </>}
              {phase === "done" && <>
                <div className="title-l">{who ? `Welcome, ${who}` : "Done"}</div>
                <div className="sub">{onboarding ? "Next: a quick look at the gestures." : "You're verified for sign-off."}</div>
              </>}
              {phase === "failed" && <>
                <div className="title-l">Let's try that again</div>
                <div className="sub">{msg}</div>
              </>}
            </motion.div>
          </AnimatePresence>
        </div>

        {phase === "name" && (
          <form className="faceid-form" onSubmit={(e) => { e.preventDefault(); start(); }}>
            <div className="field glass pill">
              <User size={15} />
              <input autoFocus value={name} onChange={(e) => setName(e.target.value)} placeholder="Your first name" maxLength={24} />
            </div>
            <button className="btn primary lg" type="submit" disabled={!name.trim()}>Continue <ArrowRight size={16} /></button>
          </form>
        )}
        {phase === "failed" && (
          <div className="faceid-form">
            <button className="btn primary lg" onClick={() => setPhase("name")}><RotateCcw size={16} /> Try again</button>
          </div>
        )}
        {phase !== "done" && <button className="btn ghost faceid-cancel" onClick={cancel}>{onboarding ? "Skip, continue as guest" : "Cancel"}</button>}
      </div>
    </motion.div>
  );
}

/* ================================================================== gaze calibration */
// exact port of canvas_app/perception/gaze.py: pursuit_dot
function pursuitDot(t: number, duration = 14.0): [number, number] {
  const u = Math.max(0, Math.min(1, t / duration));
  if (u < 0.45) {
    const a = 2 * Math.PI * (u / 0.45) - Math.PI / 2;
    return [0.5 + 0.40 * Math.cos(a), 0.5 + 0.38 * Math.sin(a)];
  }
  const v = (u - 0.45) / 0.55;
  const a = 2 * Math.PI * v;
  return [0.5 + 0.40 * Math.sin(a), 0.5 + 0.30 * Math.sin(2 * a)];
}
const CHECK: [number, number][] = [[0.5, 0.5], [0.15, 0.2], [0.85, 0.2], [0.85, 0.8], [0.15, 0.8]];
const PURSUIT_S = 14, CHECK_S = 1.6, LEAD_S = 1.0;

export function CalibrationScreen() {
  const setUi = useStore((s) => s.setUi);
  const [phase, setPhase] = useState<"intro" | "run" | "wait" | "done" | "failed">("intro");
  const [result, setResult] = useState<{ quality?: string; check_error?: number | null; message?: string }>({});
  const dot = useRef<HTMLDivElement>(null);
  const t0 = useRef(0);

  useEffect(() => onEvent((ev, replay) => {
    if (replay || ev.type !== "calibration") return;
    if (ev.phase === "done") { setResult({ quality: String(ev.quality ?? ""), check_error: ev.check_error as number | null }); setPhase("done"); }
    if (ev.phase === "failed") { setResult({ message: String(ev.message ?? "") }); setPhase("failed"); }
  }), []);

  useEffect(() => {
    if (phase !== "run") return;
    let raf = 0;
    const loop = (now: number) => {
      const t = (now - t0.current) / 1000 - LEAD_S;
      let p: [number, number] = [0.5, 0.5];
      let scale = 1;
      if (t < 0) { p = pursuitDot(0); scale = 0.6 + 0.4 * Math.min(1, (t + LEAD_S) / LEAD_S); }
      else if (t < PURSUIT_S) p = pursuitDot(t);
      else {
        const k = Math.floor((t - PURSUIT_S) / CHECK_S);
        if (k >= CHECK.length) { setPhase("wait"); return; }
        p = CHECK[k];
        const f = ((t - PURSUIT_S) % CHECK_S) / CHECK_S;
        scale = f < 0.2 ? 0.4 + 3 * f : 1 - 0.25 * Math.sin(f * Math.PI);
      }
      if (dot.current) dot.current.style.transform = `translate3d(${p[0] * window.innerWidth}px, ${p[1] * window.innerHeight}px, 0) translate(-50%, -50%) scale(${scale})`;
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [phase]);

  const begin = async () => {
    const r = await api("calibrate/start", {});
    if (!r) return;
    t0.current = performance.now();
    setPhase("run");
  };

  return (
    <motion.div className="screen calib" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
      {phase === "run" && <div ref={dot} className="calib-dot"><i /></div>}
      <AnimatePresence mode="wait">
        {phase !== "run" && (
          <motion.div key={phase} className="glass strong calib-card" {...sheet}>
            {phase === "intro" && <>
              <Crosshair size={26} className="calib-icon" />
              <div className="title-l">Follow the dot with your eyes</div>
              <div className="sub">Move your head naturally. About 20 seconds: a smooth path, then five quick points.</div>
              <div className="calib-btns">
                <button className="btn ghost" onClick={() => setUi({ screen: "start" })}>Cancel</button>
                <button className="btn primary lg" onClick={begin}>Start <ArrowRight size={16} /></button>
              </div>
            </>}
            {phase === "wait" && <><Loader2 size={26} className="spin calib-icon" /><div className="title-l">Measuring accuracy…</div></>}
            {phase === "done" && <>
              <div className={`calib-q q-${result.quality}`}>{result.quality === "good" ? "Great" : result.quality === "ok" ? "Good enough" : "Not precise yet"}</div>
              <div className="sub">Average error {result.check_error != null ? `${Math.round(result.check_error * 100)}% of the screen` : "not measured"}.
                {result.quality === "poor" ? " Better light on your face helps." : ""}</div>
              <div className="calib-btns">
                <button className="btn ghost" onClick={() => setPhase("intro")}><RotateCcw size={15} /> Again</button>
                <button className="btn primary lg" onClick={() => setUi({ screen: "main" })}>Done <Check size={16} /></button>
              </div>
            </>}
            {phase === "failed" && <>
              <div className="title-l">Let's try that again</div>
              <div className="sub">{result.message || "Keep your face in view of the camera."}</div>
              <div className="calib-btns">
                <button className="btn ghost" onClick={() => setUi({ screen: "start" })}>Cancel</button>
                <button className="btn primary lg" onClick={() => setPhase("intro")}><RotateCcw size={15} /> Retry</button>
              </div>
            </>}
          </motion.div>
        )}
      </AnimatePresence>
    </motion.div>
  );
}
