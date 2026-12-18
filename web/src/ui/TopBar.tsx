import type React from "react";
import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Check, Hand, Mic, MicOff, Power, ScanFace, ShieldCheck, Sparkles, TriangleAlert, User, X } from "lucide-react";
import { onEvent, send, useStore } from "../lib/store";
import { GESTURE_NAMES, phrase } from "../lib/names";
import type { DecisionEvent } from "../lib/types";

/* ------------------------------------------------------------------ brand */
export function Brand() {
  const work = useStore((s) => s.work);
  const engine = useStore((s) => s.catalog?.engine);
  return (
    <div className="brand">
      <svg className="brand-mark" viewBox="0 0 32 32" aria-hidden>
        <defs>
          <linearGradient id="bm" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor="#eaf6ff" />
            <stop offset="1" stopColor="#7fb6ff" />
          </linearGradient>
        </defs>
        <circle cx="16" cy="16" r="14.5" fill="none" stroke="url(#bm)" strokeWidth="1.6" />
        {Array.from({ length: 9 }, (_, k) => (
          <path key={k} d="M16 16 C 17.5 11, 20 8.5, 22.5 6.5" stroke="url(#bm)" strokeWidth="1.5" fill="none"
            strokeLinecap="round" transform={`rotate(${k * 40} 16 16)`} opacity={0.9} />
        ))}
        <circle cx="16" cy="16" r="3.2" fill="url(#bm)" />
      </svg>
      <div className="brand-text">
        <div className="brand-name">TF-1 Service</div>
        <div className="brand-sub mono">{work?.id ?? "WO-…"} · {engine?.serial ?? "ESN —"}</div>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ island */
interface Activity {
  key: number;
  icon: "mic" | "hand" | "check" | "warn" | "nova" | "user" | "x" | "power";
  tone: "accent" | "ok" | "warn" | "fault" | "nova" | "plain";
  title: string;
  detail?: string;
  ms: number;
}

const ICONS = { mic: Mic, hand: Hand, check: Check, warn: TriangleAlert, nova: Sparkles, user: ScanFace, x: X, power: Power };

function useActivity(): Activity | null {
  const [act, setAct] = useState<Activity | null>(null);
  const seq = useRef(0);
  const timer = useRef(0);
  useEffect(() => {
    const show = (a: Omit<Activity, "key">) => {
      window.clearTimeout(timer.current);
      setAct({ ...a, key: ++seq.current });
      timer.current = window.setTimeout(() => setAct(null), a.ms);
    };
    const off = onEvent((ev, replay) => {
      if (replay) return;
      switch (ev.type) {
        case "transcript":
          if (ev.text) show({ icon: "mic", tone: "accent", title: `“${String(ev.text)}”`,
            detail: ev.latency_ms ? `understood in ${Math.round(Number(ev.latency_ms))} ms` : undefined, ms: 3800 });
          break;
        case "gesture":
          if (ev.label && ev.label !== "none")
            show({ icon: "hand", tone: "accent", title: GESTURE_NAMES[String(ev.label)] ?? String(ev.label),
              detail: `${Math.round(Number(ev.conf ?? 0) * 100)}% · ${ev.hand ?? ""} hand`, ms: 2200 });
          break;
        case "action":
          show({ icon: ev.ok ? "check" : "warn", tone: ev.ok ? "ok" : "warn", title: String(ev.message || phrase(String(ev.command), ev.target as string)),
            detail: ev.how === "fusion" ? "voice · gesture · gaze fused" : ev.how === "confirm" ? "confirmed" : undefined, ms: 3600 });
          break;
        case "decision": {
          const d = ev as unknown as DecisionEvent;
          if (d.kind === "ignore" && d.reason && !/gate|toggle|no command/i.test(d.reason))
            show({ icon: "x", tone: "plain", title: "Not acted on", detail: d.reason, ms: 2600 });
          break;
        }
        case "toggle":
          show({ icon: "power", tone: ev.on ? "ok" : "plain", title: ev.on ? "Listening for commands" : "Paused",
            detail: ev.on ? "look here and talk, or point at a part" : "wave or say “Hey Nova” to start", ms: 2600 });
          break;
        case "user":
          if (ev.id && ev.id !== "guest") show({ icon: "user", tone: "ok", title: `Hi, ${String(ev.name)}`, detail: String(ev.role ?? ""), ms: 3000 });
          break;
        case "liveness":
          if (ev.state === "passed") show({ icon: "check", tone: "ok", title: "Verified", detail: "sign-off unlocked", ms: 3000 });
          break;
      }
    });
    return () => { off(); window.clearTimeout(timer.current); };
  }, []);
  return act;
}

export function Island() {
  const act = useActivity();
  const toasts = useStore((s) => s.toasts);
  const connected = useStore((s) => s.connected);
  const on = useStore((s) => (s.live?.gates?.G_toggle ?? 0) > 0.5);
  const listening = useStore((s) => Boolean(s.live?.speech?.listening));
  const speechReady = useStore((s) => Boolean(s.live?.speech?.ready));
  const thinking = useStore((s) => Boolean(s.live?.assistant?.answering) || Boolean(s.live?.episode));
  const nova = useStore((s) => s.live?.assistant?.name ?? "Nova");
  const toast = toasts[toasts.length - 1];

  let body: React.ReactElement;
  let key: string;
  if (!connected) {
    key = "conn";
    body = <IslandRow icon={<span className="spinner" />} title="Connecting to the system…" tone="plain" />;
  } else if (toast) {
    key = `t${toast.id}`;
    body = <IslandRow icon={toast.level === "warn" ? <TriangleAlert size={15} /> : <Sparkles size={15} />}
      title={toast.text} tone={toast.level === "warn" ? "warn" : "accent"} />;
  } else if (act) {
    const I = ICONS[act.icon];
    key = `a${act.key}`;
    body = <IslandRow icon={<I size={15} />} title={act.title} detail={act.detail} tone={act.tone} />;
  } else {
    key = `idle${on}${listening}${thinking}`;
    body = (
      <div className="island-idle">
        <span className={`dot ${on ? "live" : ""}`} style={{ color: on ? "var(--ok)" : "var(--ink-4)" }} />
        <span className="island-idle-text">
          {!on ? `Paused · wave or say “Hey ${nova}”` : thinking ? `${nova} is on it` : listening ? "Listening" : "Ready"}
        </span>
        {speechReady ? <Mic size={13} className="island-mic" style={{ opacity: listening ? 1 : 0.45 }} /> :
          <MicOff size={13} className="island-mic" style={{ opacity: 0.45 }} />}
      </div>
    );
  }

  return (
    <motion.div className="island" layout transition={{ type: "spring", stiffness: 420, damping: 34 }}>
      <AnimatePresence mode="popLayout" initial={false}>
        <motion.div key={key} className="island-inner" initial={{ opacity: 0, filter: "blur(6px)", scale: 0.96 }}
          animate={{ opacity: 1, filter: "blur(0px)", scale: 1 }} exit={{ opacity: 0, filter: "blur(6px)", scale: 0.96 }}
          transition={{ duration: 0.28, ease: [0.16, 1, 0.3, 1] }}>
          {body}
        </motion.div>
      </AnimatePresence>
    </motion.div>
  );
}

function IslandRow({ icon, title, detail, tone }: { icon: React.ReactElement; title: string; detail?: string; tone: Activity["tone"] }) {
  return (
    <div className={`island-row tone-${tone}`}>
      <span className="island-icon">{icon}</span>
      <span className="island-title">{title}</span>
      {detail && <span className="island-detail">{detail}</span>}
    </div>
  );
}

/* ------------------------------------------------------------------ engage toggle + user */
export function EngageToggle() {
  const on = useStore((s) => (s.live?.gates?.G_toggle ?? 0) > 0.5);
  return (
    <button className={`glass pill engage ${on ? "on" : ""}`} onClick={() => send({ type: "toggle", on: !on })}
      title="System on/off (or wave)">
      <span className="engage-knob"><Power size={13} /></span>
      <span>{on ? "On" : "Off"}</span>
    </button>
  );
}

export function UserChip() {
  const user = useStore((s) => s.live?.user);
  const setUi = useStore((s) => s.setUi);
  const guest = !user || user.id === "guest";
  return (
    <button className="glass pill user-chip" onClick={() => setUi({ screen: "start" })} title="Sign-in & setup">
      <span className={`avatar ${guest ? "guest" : ""}`}>{guest ? <User size={13} /> : user!.name.slice(0, 1).toUpperCase()}</span>
      <span className="user-name">{guest ? "Guest" : user!.name}</span>
      {!guest && user?.verified && <ShieldCheck size={14} className="verified" />}
    </button>
  );
}

export function TopBar() {
  return (
    <div className="topbar">
      <Brand />
      <div className="topbar-center">
        <EngageToggle />
        <Island />
        <UserChip />
      </div>
    </div>
  );
}
