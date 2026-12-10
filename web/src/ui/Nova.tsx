import { useEffect, useRef, useState } from "react";
import { Orb } from "./Orb";
import { AnimatePresence, motion } from "motion/react";
import { CornerDownLeft, Keyboard, Sparkles, Volume2, VolumeX } from "lucide-react";
import { send, useStore } from "../lib/store";
import { stopSpeaking } from "../lib/tts";

/* Nova: the voice assistant's presence at the bottom of the screen: live captions of what the user
   is saying, Nova's answer, the orb (ui/Orb.tsx) and the typed fallback. */

/* ------------------------------------------------------------------ captions */
function Captions() {
  const bubble = useStore((s) => s.bubble);
  const transcript = useStore((s) => s.transcript);
  const partial = useStore((s) => s.partial);
  const listening = useStore((s) => Boolean(s.live?.speech?.listening));
  const awake = useStore((s) => Boolean(s.live?.speech?.awake));
  const name = useStore((s) => s.live?.assistant?.name ?? "Nova");
  const [now, setNow] = useState(performance.now());
  useEffect(() => { const i = window.setInterval(() => setNow(performance.now()), 250); return () => window.clearInterval(i); }, []);
  const showBubble = bubble && (!bubble.done || now - bubble.t < 9000 + bubble.text.length * 40);
  // live words while the user talks (rough), then the final transcript replaces them
  const livePartial = partial && (listening || now - partial.t < 1500) && (!transcript || partial.t > transcript.t);
  const showUser = !livePartial && transcript && now - transcript.t < 6000 && (!bubble || transcript.t >= bubble.t - 200 || !showBubble);
  const hint = awake && !livePartial && !(transcript && now - transcript.t < 1500);
  return (
    <div className="captions">
      <AnimatePresence mode="popLayout">
        {hint && (
          <motion.div key="hint" className="cap-hint" initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }} transition={{ duration: 0.2 }}>
            Listening…
          </motion.div>
        )}
        {livePartial && (
          <motion.div key="partial" className="cap-user live" initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }} transition={{ duration: 0.15 }}>
            {partial!.text}
          </motion.div>
        )}
        {showUser && (
          <motion.div key={`u${transcript!.t}`} className="cap-user" initial={{ opacity: 0.6 }} animate={{ opacity: 1 }}
            exit={{ opacity: 0, y: -6 }} transition={{ duration: 0.2 }}>
            “{transcript!.text}”
          </motion.div>
        )}
        {showBubble && (
          <motion.div key={`b${bubble!.id}`} className={`cap-nova ${bubble!.priority === 2 ? "safety" : ""}`}
            initial={{ opacity: 0, y: 10, filter: "blur(6px)" }} animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
            exit={{ opacity: 0, y: -8, filter: "blur(6px)" }} transition={{ duration: 0.4, ease: [0.16, 1, 0.3, 1] }}>
            <span className="cap-name"><Sparkles size={12} /> {name}</span>
            {bubble!.text ? <span className="cap-text">{bubble!.text}</span> : <span className="cap-dots"><i /><i /><i /></span>}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

/* ------------------------------------------------------------------ typed fallback */
function CommandBox() {
  const [open, setOpen] = useState(false);
  const [text, setText] = useState("");
  const inp = useRef<HTMLInputElement>(null);
  const tts = useStore((s) => s.ui.tts);
  const setUi = useStore((s) => s.setUi);
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (e.key === "/" && tag !== "INPUT") { e.preventDefault(); setOpen(true); }
      if (e.key === "Escape") setOpen(false);
    };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, []);
  useEffect(() => { if (open) window.setTimeout(() => inp.current?.focus(), 60); }, [open]);
  const submit = () => {
    const t = text.trim();
    if (!t) return;
    send({ type: "text", text: t });
    setText("");
    setOpen(false);
  };
  return (
    <div className="cmdbox">
      <motion.div layout className={`glass pill cmd-pill ${open ? "open" : ""}`} transition={{ type: "spring", stiffness: 420, damping: 34 }}>
        {open ? (
          <form onSubmit={(e) => { e.preventDefault(); submit(); }} className="cmd-form">
            <Keyboard size={14} className="cmd-icon" />
            <input ref={inp} value={text} onChange={(e) => setText(e.target.value)} placeholder="Type a command or ask Nova…"
              onBlur={() => !text && setOpen(false)} />
            <button type="submit" className="cmd-send" aria-label="Send"><CornerDownLeft size={14} /></button>
          </form>
        ) : (
          <button className="cmd-closed" onClick={() => setOpen(true)}>
            <Keyboard size={13} /><span>Type instead</span><kbd>/</kbd>
          </button>
        )}
      </motion.div>
      <button className="icon-btn small" title={tts ? "Mute Nova's voice" : "Unmute Nova's voice"}
        onClick={() => { if (tts) stopSpeaking(); setUi({ tts: !tts }); }}>
        {tts ? <Volume2 size={14} /> : <VolumeX size={14} />}
      </button>
    </div>
  );
}

export function Nova() {
  return (
    <div className="nova">
      <Captions />
      <Orb />
      <CommandBox />
    </div>
  );
}
