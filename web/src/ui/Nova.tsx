import { useEffect, useRef, useState } from "react";
import { Orb } from "./Orb";
import { AnimatePresence, motion } from "motion/react";
import { BellRing, CornerDownLeft, Keyboard, Sparkles, Volume2, VolumeX } from "lucide-react";
import { send, useStore } from "../lib/store";
import { stopSpeaking } from "../lib/tts";

/* Nova: the voice assistant's presence at the bottom of the screen: live captions of what the user
   is saying, Nova's answer, the orb (ui/Orb.tsx) and the typed fallback. */

/* ------------------------------------------------------------------ captions */
// shown in turn while idle (wake-word mode), so a first-time user learns what they can say
const EXAMPLES: [string, string][] = [["inspect fan blade 7", ""], ["what's wrong with this engine?", ""],
  ["fix the hot EGT probe", ""], ["mark this", " while pointing at a part"], ["open up the engine", ""]];

function Captions() {
  const bubble = useStore((s) => s.bubble);
  const transcript = useStore((s) => s.transcript);
  const partial = useStore((s) => s.partial);
  const listening = useStore((s) => Boolean(s.live?.speech?.listening));
  const awake = useStore((s) => Boolean(s.live?.speech?.awake));
  const wakeWord = useStore((s) => Boolean(s.live?.speech?.wake_word));
  const pending = useStore((s) => Boolean(s.live?.pending));
  const name = useStore((s) => s.live?.assistant?.name ?? "Nova");
  const [now, setNow] = useState(performance.now());
  useEffect(() => { const i = window.setInterval(() => setNow(performance.now()), 250); return () => window.clearInterval(i); }, []);
  const showBubble = bubble && (!bubble.done || now - bubble.t < 9000 + bubble.text.length * 40);
  // While the user talks: a "Listening" indicator, not the live words. Those come from a small fast
  // recogniser (used only to spot "Hey Nova" and the end of a command) and are often wrong; showing
  // them made the system look like it misheard (12 Dec). The accurate Whisper text follows ~0.2-0.5 s
  // after the user stops.
  const livePartial = partial && (listening || now - partial.t < 1500) && (!transcript || partial.t > transcript.t);
  // what the system ignored as room chatter is not captioned: only what it acted on or answers
  const addressed = transcript && transcript.intent !== "other" && transcript.intent !== "empty";
  const showUser = !livePartial && addressed && now - transcript!.t < 6000 && (!bubble || transcript!.t >= bubble.t - 200 || !showBubble);
  const hint = (awake || livePartial) && !(transcript && now - transcript.t < 1500 && !livePartial);
  // wake-word mode: when nothing else is shown, a quiet reminder of how to call the assistant
  const idle = wakeWord && !hint && !showUser && !showBubble && !pending;
  const tip = Math.floor(now / 6000) % (EXAMPLES.length + 1);
  return (
    <div className="captions">
      <AnimatePresence mode="popLayout">
        {hint && (
          <motion.div key="hint" className="cap-hint" initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }} transition={{ duration: 0.2 }}>
            Listening <span className="cap-dots"><i /><i /><i /></span>
          </motion.div>
        )}
        {idle && (
          <motion.div key="idle" className="cap-idle" initial={{ opacity: 0 }} animate={{ opacity: 1 }}
            exit={{ opacity: 0 }} transition={{ duration: 0.4, delay: 0.6 }}>
            <AnimatePresence mode="wait">
              <motion.span key={tip} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
                transition={{ duration: 0.35 }}>
                {tip === 0 ? <>Look here and talk, or say “Hey {name}”</> : <>Try “Hey {name}, {EXAMPLES[tip - 1][0]}”{EXAMPLES[tip - 1][1]}</>}
              </motion.span>
            </AnimatePresence>
          </motion.div>
        )}
        {showUser && (
          <motion.div key={`u${transcript!.t}`} className="cap-user" initial={{ opacity: 0.6 }} animate={{ opacity: 1 }}
            exit={{ opacity: 0, y: -6 }} transition={{ duration: 0.2 }}>
            “{transcript!.text}”
          </motion.div>
        )}
        {showBubble && (
          <motion.div key={`b${bubble!.id}`} className={`cap-nova ${bubble!.priority === 2 ? "safety" : bubble!.topic === "reminder" ? "reminder" : ""}`}
            initial={{ opacity: 0, y: 10, filter: "blur(6px)" }} animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
            exit={{ opacity: 0, y: -8, filter: "blur(6px)" }} transition={{ duration: 0.4, ease: [0.16, 1, 0.3, 1] }}>
            <span className="cap-name">{bubble!.topic === "reminder" ? <BellRing size={12} /> : <Sparkles size={12} />} {name}</span>
            {bubble!.text ? <span className="cap-text">{bubble!.text}</span> : !bubble!.acting && <span className="cap-dots"><i /><i /><i /></span>}
            {bubble!.acting && !bubble!.done && <span className="cap-acting"><span className="cap-dots"><i /><i /><i /></span>{bubble!.acting}</span>}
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
