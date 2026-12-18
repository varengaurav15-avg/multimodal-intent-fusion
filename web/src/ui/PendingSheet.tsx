import { useEffect, useRef } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Check, HelpCircle, Pointer, ShieldAlert, Sparkles, ThumbsUp, X } from "lucide-react";
import { send, useStore } from "../lib/store";
import { phrase, verb } from "../lib/names";
import type { PendingView } from "../lib/types";

/* Questions the system asks back: confirm / clarify (two options) / which part / Nova's suggestion. */
export function PendingSheet() {
  const p = useStore((s) => s.live?.pending ?? null);
  const key = p ? `${p.kind}-${p.episode}-${p.options.map((o) => o.target).join(",")}` : "none";
  return (
    <div className="pending-slot">
      <AnimatePresence>
        {p && (
          <motion.div key={key} className="glass strong pending" initial={{ opacity: 0, y: 24, scale: 0.96 }}
            animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, y: 16, scale: 0.97, filter: "blur(4px)" }}
            transition={{ type: "spring", stiffness: 380, damping: 32 }}>
            <Body p={p} />
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

function Body({ p }: { p: PendingView }) {
  const total = useRef(Math.max(p.expires_in, 1));
  const resolve = (action: string, index?: number) => send({ type: "resolve", action, ...(index !== undefined ? { index } : {}) });
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.tagName === "INPUT") return;
      if (e.key === "Enter" && (p.kind === "confirm" || p.kind === "suggest")) resolve("confirm");
      if (e.key === "Escape") resolve("cancel");
      if (p.kind === "clarify" && (e.key === "1" || e.key === "2")) resolve("choose", Number(e.key) - 1);
    };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [p.kind]);

  const opt = p.options[0];
  let icon = <HelpCircle size={18} />, eyebrow = "", title = "", hint = "";
  if (p.kind === "confirm") {
    icon = <ShieldAlert size={18} />;
    eyebrow = "Please confirm";
    title = `${phrase(opt?.command, opt?.target, opt?.target_name)}?`;
    hint = "Say “yes” or give a thumbs up";
  } else if (p.kind === "suggest") {
    icon = <Sparkles size={18} />;
    eyebrow = "Nova suggests";
    title = `${phrase(opt?.command, opt?.target, opt?.target_name)}?`;
    hint = "Say “yes”, thumbs up, or just carry on";
  } else if (p.kind === "ask_target") {
    icon = <Pointer size={18} />;
    eyebrow = `${verb(p.command)} which part?`;
    title = "Point at it, look at it, or say its name";
    hint = "e.g. “fan blade seven”";
  } else {
    eyebrow = "Which one did you mean?";
    title = "Two parts are equally likely";
    hint = "Say “the first one”, name it, or tap";
  }

  return (
    <>
      <div className="pending-top">
        <span className={`pending-icon k-${p.kind}`}>{icon}</span>
        <div className="pending-text">
          <div className="eyebrow">{eyebrow}</div>
          <div className="pending-title">{title}</div>
        </div>
        <Countdown left={p.expires_in} total={total.current} />
      </div>
      {p.kind === "clarify" && (
        <div className="pending-options">
          {p.options.slice(0, 2).map((o, i) => (
            <button key={i} className="opt" data-hand-tap={`option ${i + 1}`} onClick={() => resolve("choose", i)}>
              <span className="opt-n mono">{i + 1}</span>
              <span>{phrase(o.command, o.target, o.target_name)}</span>
            </button>
          ))}
        </div>
      )}
      <div className="pending-foot">
        <span className="tiny">{hint}</span>
        <div className="pending-btns">
          <button className="btn ghost" data-hand-tap="no" onClick={() => resolve("cancel")}><X size={15} /> {p.kind === "suggest" ? "Not now" : "Cancel"}</button>
          {(p.kind === "confirm" || p.kind === "suggest") && (
            <button className="btn primary" data-hand-tap="yes" onClick={() => resolve("confirm")}>
              {p.kind === "confirm" ? <Check size={15} /> : <ThumbsUp size={15} />} Yes
            </button>
          )}
        </div>
      </div>
    </>
  );
}

function Countdown({ left, total }: { left: number; total: number }) {
  const r = 13, c = 2 * Math.PI * r;
  const f = Math.max(0, Math.min(1, left / total));
  return (
    <div className="countdown">
      <svg viewBox="0 0 32 32">
        <circle cx="16" cy="16" r={r} className="cd-bg" />
        <circle cx="16" cy="16" r={r} className="cd-fg" strokeDasharray={c} strokeDashoffset={c * (1 - f)} />
      </svg>
      <span className="mono">{Math.ceil(left)}</span>
    </div>
  );
}
