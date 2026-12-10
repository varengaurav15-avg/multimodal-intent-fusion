import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { FlaskConical, Play, Square, X } from "lucide-react";
import { api, onEvent, useStore } from "../lib/store";

/* Test mode: the controlled grid of circles used for every measurement (not the engine scene). */
interface TTarget { id: string; name: string; x: number; y: number; r: number }
interface Cue { index: number; total: number; condition: string; spacing: number; noise: string; goal: string; instruction: string; targets: TTarget[] }

const CONDITIONS = ["voice_named", "point_deictic", "gesture_only", "conflict", "gaze_deictic"];

export function TestCanvas() {
  const setUi = useStore((s) => s.setUi);
  const [cue, setCue] = useState<Cue | null>(null);
  const [flash, setFlash] = useState<{ outcome: string; best?: string | null; goal: string } | null>(null);
  const [block, setBlock] = useState<string>("");
  const [summary, setSummary] = useState<Record<string, unknown> | null>(null);
  const [running, setRunning] = useState(false);
  const [participant, setParticipant] = useState("P01");
  const [reps, setReps] = useState(3);

  useEffect(() => onEvent((ev, replay) => {
    if (replay) return;
    if (ev.type === "trial") {
      if (ev.state === "cue") { setCue(ev as unknown as Cue); setFlash(null); }
      if (ev.state === "result") setFlash({ outcome: String(ev.outcome), best: (ev.best as { target?: string } | null)?.target ?? null, goal: String(ev.goal) });
    } else if (ev.type === "trials") {
      if (ev.state === "started") { setRunning(true); setSummary(null); }
      if (ev.state === "block") setBlock(String(ev.noise));
      if (ev.state === "finished") { setRunning(false); setCue(null); setSummary((ev.summary as Record<string, unknown>) ?? {}); }
    }
  }), []);

  const start = async () => {
    const r = await api("trials/start", { participant, conditions: CONDITIONS, spacings: [0.26, 0.15, 0.09], noise: ["quiet", "noise_high"], reps });
    if (r) setRunning(true);
  };
  const stop = async () => { await api("trials/stop", {}); setRunning(false); setCue(null); };
  const exit = async () => { if (running) await stop(); await api("mode", { mode: "demo" }); setUi({ screen: "start" }); };

  return (
    <motion.div className="screen test" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
      <div className="test-grid-bg" />
      {cue && cue.targets.map((t) => {
        const goal = t.id === cue.goal;
        const res = flash && (t.id === flash.best ? (flash.outcome === "correct" ? "hit" : "miss") : "");
        return (
          <motion.div key={`${cue.index}-${t.id}`} className={`ttarget ${goal ? "goal" : ""} ${res ?? ""}`}
            initial={{ scale: 0.6, opacity: 0 }} animate={{ scale: 1, opacity: 1 }} transition={{ type: "spring", stiffness: 300, damping: 22 }}
            style={{ left: `${t.x * 100}%`, top: `${t.y * 100}%`, width: `${t.r * 200}vw`, height: `${t.r * 200}vw` }}>
            <span>{t.name}</span>
          </motion.div>
        );
      })}

      <div className="glass pill test-bar">
        <FlaskConical size={15} />
        {cue ? <>
          <span className="mono">{cue.index + 1}/{cue.total}</span>
          <span className="chip">{cue.condition.replace(/_/g, " ")}</span>
          <span className="chip mono">spacing {cue.spacing}</span>
          <span className={`chip ${cue.noise !== "quiet" ? "warn" : ""}`}>{cue.noise.replace("_", " ")}</span>
        </> : <span>{running ? `Starting${block ? ` · ${block}` : ""}…` : "Test mode"}</span>}
        {running ? <button className="btn ghost" onClick={stop}><Square size={13} /> Stop</button> : null}
        <button className="icon-btn" onClick={exit}><X size={15} /></button>
      </div>

      <AnimatePresence mode="wait">
        {cue && (
          <motion.div key={cue.index} className="test-instr glass strong" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
            {cue.instruction}
          </motion.div>
        )}
      </AnimatePresence>
      <AnimatePresence>
        {flash && (
          <motion.div className={`test-flash o-${flash.outcome}`} initial={{ opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0 }}>
            {flash.outcome}
          </motion.div>
        )}
      </AnimatePresence>

      {!running && !cue && (
        <div className="glass strong test-setup">
          {summary ? <>
            <div className="title-l">Session finished</div>
            <pre className="mono test-summary">{JSON.stringify(summary, null, 1).slice(0, 900)}</pre>
          </> : <>
            <div className="title-l">Conflict trials</div>
            <div className="sub">5 conditions × 3 spacings × quiet / loud × reps. About 15 minutes. Pink noise plays from the speakers.</div>
          </>}
          <div className="test-form">
            <label>Participant <input className="glass pill" value={participant} onChange={(e) => setParticipant(e.target.value.toUpperCase())} /></label>
            <label>Reps <input className="glass pill" type="number" min={1} max={6} value={reps} onChange={(e) => setReps(Number(e.target.value) || 1)} /></label>
          </div>
          <button className="btn primary lg" onClick={start}><Play size={15} /> Start session</button>
        </div>
      )}
    </motion.div>
  );
}
