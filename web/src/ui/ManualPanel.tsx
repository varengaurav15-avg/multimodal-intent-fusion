import type React from "react";
import { useEffect, useMemo, useState } from "react";
import { AnimatePresence, LayoutGroup, motion } from "motion/react";
import { BookOpen, Check, ClipboardList, FileText, History, Thermometer, TriangleAlert, Waves, Wrench } from "lucide-react";
import { send, useStore } from "../lib/store";
import { partName, toolName, verb } from "../lib/names";
import type { Fault, Reading } from "../lib/types";

type Tab = "procedure" | "faults" | "log";

export function ManualPanel() {
  const [tab, setTab] = useState<Tab>("procedure");
  return (
    <section className="glass panel manual">
      <header className="panel-head">
        <div className="panel-title"><BookOpen size={15} /> <span>Maintenance manual</span></div>
      </header>
      <LayoutGroup id="manual-tabs">
        <div className="seg manual-tabs">
          {([["procedure", "Procedure"], ["faults", "Work order"], ["log", "Log"]] as [Tab, string][]).map(([k, label]) => (
            <button key={k} className={tab === k ? "on" : ""} onClick={() => setTab(k)}>
              {tab === k && <motion.span layoutId="seg-bg" className="seg-bg" transition={{ type: "spring", stiffness: 500, damping: 38 }} />}
              {label}
            </button>
          ))}
        </div>
      </LayoutGroup>
      <div className="panel-body scroll">
        <AnimatePresence mode="wait" initial={false}>
          <motion.div key={tab} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -4 }}
            transition={{ duration: 0.22, ease: [0.16, 1, 0.3, 1] }}>
            {tab === "procedure" && <Procedure />}
            {tab === "faults" && <Faults onOpen={() => setTab("procedure")} />}
            {tab === "log" && <Log />}
          </motion.div>
        </AnimatePresence>
      </div>
      <PartCard />
    </section>
  );
}

/* ------------------------------------------------------------------ procedure */
function useActiveFault(): Fault | null {
  return useStore((s) => {
    const w = s.work;
    if (!w) return null;
    return w.faults.find((f) => f.part === w.active) ?? w.faults.find((f) => !f.done) ?? w.faults[0] ?? null;
  });
}

function Procedure() {
  const fault = useActiveFault();
  if (!fault) return <Empty icon={<ClipboardList size={18} />} text="Loading the work order…" />;
  const total = fault.steps.length;
  const cur = Math.min(fault.step, total);
  return (
    <div className="proc">
      <div className="taskcard">
        <div className="taskcard-top">
          <span className="chip mono">{fault.task_card}</span>
          <span className={`chip ${fault.done ? "ok" : fault.severity === "high" ? "fault" : "warn"}`}>
            {fault.done ? "Complete" : `${fault.severity} priority`}
          </span>
        </div>
        <div className="title-l taskcard-title">{fault.title}</div>
        <div className="sub">{fault.finding}</div>
        <div className="taskcard-progress">
          <div className="bar"><i style={{ width: `${(cur / Math.max(1, total)) * 100}%`, background: fault.done ? "var(--ok)" : undefined }} /></div>
          <span className="tiny mono">{cur}/{total}</span>
        </div>
      </div>

      <ol className="steps">
        {fault.steps.map((st, i) => {
          const state = i < cur ? "done" : i === cur ? "current" : "todo";
          return (
            <motion.li key={i} className={`step ${state}`} layout transition={{ type: "spring", stiffness: 400, damping: 36 }}>
              <span className="step-num">{state === "done" ? <Check size={12} strokeWidth={3} /> : i + 1}</span>
              <div className="step-body">
                <div className="step-text">{st.text}</div>
                {state === "current" && (
                  <motion.div className="step-detail" initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: "auto" }}
                    transition={{ duration: 0.35, ease: [0.16, 1, 0.3, 1] }}>
                    {st.spec && <div className="spec mono">{st.spec}</div>}
                    {st.warning && (
                      <div className="warning"><TriangleAlert size={14} /><span>{st.warning}</span></div>
                    )}
                    {st.tools && st.tools.length > 0 && (
                      <div className="step-tools">
                        {st.tools.map((t) => <span key={t} className="chip"><Wrench size={11} />{toolName(t)}</span>)}
                      </div>
                    )}
                    <div className="say">
                      <span className="tiny">Say</span>
                      <span className="say-phrase">“{sayFor(st.command, st.part)}”</span>
                    </div>
                  </motion.div>
                )}
              </div>
            </motion.li>
          );
        })}
      </ol>
      {fault.done && <div className="done-banner"><Check size={15} /> Task card complete. Next fault is in the work order.</div>}
    </div>
  );
}

function sayFor(cmd: string, part: string): string {
  if (!cmd) return "next step";
  const name = part ? partName(part).toLowerCase() : "";
  if (cmd === "complete") return "sign off";
  if (cmd === "next_step") return "next step";
  return name ? `${verb(cmd).toLowerCase()} ${name}` : verb(cmd).toLowerCase();
}

/* ------------------------------------------------------------------ faults */
function Faults({ onOpen }: { onOpen: () => void }) {
  const work = useStore((s) => s.work);
  if (!work) return <Empty icon={<ClipboardList size={18} />} text="Loading the work order…" />;
  const done = work.faults.filter((f) => f.done).length;
  return (
    <div className="faults">
      <div className="wo-head">
        <div>
          <div className="eyebrow">Work order</div>
          <div className="title mono">{work.id}</div>
        </div>
        <Ring value={done / Math.max(1, work.faults.length)} label={`${done}/${work.faults.length}`} />
      </div>
      {work.faults.map((f) => {
        const active = f.part === work.active;
        return (
          <button key={f.part} className={`fault-card ${active ? "active" : ""} ${f.done ? "done" : ""}`}
            onClick={() => { send({ type: "command", command: "inspect", target: f.part }); onOpen(); }}>
            <span className={`sev sev-${f.done ? "done" : f.severity}`} />
            <div className="fault-main">
              <div className="fault-title">{f.title}</div>
              <div className="tiny">{f.name} · <span className="mono">{f.task_card}</span></div>
              <div className="bar fault-bar"><i style={{ width: `${(f.step / Math.max(1, f.steps.length)) * 100}%`,
                background: f.done ? "var(--ok)" : undefined }} /></div>
            </div>
            {f.done ? <Check size={16} className="fault-check" /> : <span className="tiny mono">{f.step}/{f.steps.length}</span>}
          </button>
        );
      })}
      <a className="btn report-btn" href="/api/report.html" target="_blank" rel="noreferrer"><FileText size={15} /> Maintenance report</a>
    </div>
  );
}

function Ring({ value, label }: { value: number; label: string }) {
  const r = 17, c = 2 * Math.PI * r;
  return (
    <div className="ring">
      <svg viewBox="0 0 44 44">
        <circle cx="22" cy="22" r={r} className="ring-bg" />
        <motion.circle cx="22" cy="22" r={r} className="ring-fg" strokeDasharray={c}
          animate={{ strokeDashoffset: c * (1 - value) }} transition={{ type: "spring", stiffness: 120, damping: 20 }} />
      </svg>
      <span className="mono">{label}</span>
    </div>
  );
}

/* ------------------------------------------------------------------ log */
function Log() {
  const work = useStore((s) => s.work);
  const items = useMemo(() => {
    if (!work) return [];
    const a = work.history.map((h) => ({ t: h.t, kind: "action", text: h.message, who: h.user }));
    const n = work.notes.map((x) => ({ t: x.t, kind: "note", text: `${x.part ? partName(x.part) + ": " : ""}${x.text}`, who: x.user }));
    const s = work.signoffs.map((x) => ({ t: x.t, kind: "sign", text: `Signed off ${x.fault}`, who: x.user }));
    return [...a, ...n, ...s].sort((p, q) => (p.t < q.t ? 1 : -1));
  }, [work]);
  if (!items.length) return <Empty icon={<History size={18} />} text="Actions, notes and sign-offs appear here." />;
  return (
    <ul className="log">
      {items.map((it, i) => (
        <li key={i} className={`log-item ${it.kind}`}>
          <span className="log-dot" />
          <div>
            <div className="log-text">{it.text}</div>
            <div className="tiny mono">{String(it.t).slice(-8)} · {it.who}</div>
          </div>
        </li>
      ))}
    </ul>
  );
}

/* ------------------------------------------------------------------ selected part card */
function PartCard() {
  const selected = useStore((s) => s.work?.selected ?? null);
  const part = useStore((s) => s.catalog?.parts.find((p) => p.id === selected) ?? null);
  const status = useStore((s) => (selected ? s.work?.status?.[selected] : undefined) ?? "ok");
  const reading = useStore((s) => (selected ? s.work?.sensors?.[selected] ?? null : null));
  const fault = useStore((s) => s.work?.faults.find((f) => f.part === selected) ?? null);
  return (
    <AnimatePresence>
      {part && (
        <motion.div key={part.id} className="partcard" initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: 14 }} transition={{ type: "spring", stiffness: 380, damping: 34 }}>
          <div className="partcard-top">
            <div>
              <div className="eyebrow">{part.group}</div>
              <div className="title">{part.name}</div>
              <div className="tiny mono">P/N {part.part_number}</div>
            </div>
            <span className={`chip status-${status}`}>{status.replace("_", " ")}</span>
          </div>
          {fault && !fault.done && <div className="partcard-finding"><TriangleAlert size={13} /> {fault.finding}</div>}
          {reading && <Sensor reading={reading} kind={part.sensor} />}
          <PartActions id={part.id} removable={part.removable} />
        </motion.div>
      )}
    </AnimatePresence>
  );
}

function Sensor({ reading, kind }: { reading: Reading; kind: string | null }) {
  const frac = Math.min(1.25, reading.value / Math.max(1e-6, reading.limit));
  const over = reading.value > reading.limit;
  const Icon = kind === "vibration" ? Waves : Thermometer;
  return (
    <div className={`sensor ${over ? "over" : ""}`}>
      <div className="sensor-top">
        <span className="tiny"><Icon size={12} /> live {kind ?? "reading"}</span>
        <span className="sensor-val mono">{reading.value.toFixed(reading.value < 20 ? 2 : 0)}<small> {reading.unit}</small></span>
      </div>
      <div className="sensor-bar">
        <motion.i animate={{ width: `${(frac / 1.25) * 100}%` }} transition={{ type: "spring", stiffness: 140, damping: 22 }} />
        <span className="sensor-limit" style={{ left: `${(1 / 1.25) * 100}%` }} />
      </div>
      <div className="tiny mono">limit {reading.limit} {reading.unit}{over ? " · OVER LIMIT" : ""}</div>
    </div>
  );
}

function PartActions({ id, removable }: { id: string; removable: boolean }) {
  const cmds = ["inspect", "mark", ...(removable ? ["remove", "replace"] : []), "tighten"].filter((c) =>
    c !== "tighten" || id.startsWith("bolt") || id.startsWith("egt") || id.startsWith("conn"));
  return (
    <div className="part-actions">
      {cmds.map((c) => (
        <button key={c} className="chip action-chip" onClick={() => send({ type: "command", command: c, target: id })}>{verb(c)}</button>
      ))}
    </div>
  );
}

function Empty({ icon, text }: { icon: React.ReactElement; text: string }) {
  const [show, setShow] = useState(false);
  useEffect(() => { const t = window.setTimeout(() => setShow(true), 150); return () => window.clearTimeout(t); }, []);
  return show ? <div className="empty">{icon}<span>{text}</span></div> : null;
}
