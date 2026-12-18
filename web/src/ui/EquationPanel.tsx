import { useEffect, useRef, useState, type ReactNode } from "react";
import { AnimatePresence, animate, motion } from "motion/react";
import { ChevronDown, Sigma } from "lucide-react";
import { useStore } from "../lib/store";
import { MODALITY_COLOR, MODALITY_LABEL, fmt, phrase } from "../lib/names";
import type { CandidateScore, DecisionEvent } from "../lib/types";

/* The fusion equation, replayed term by term for every decision:
   Score(c,p) = G_toggle · I_intent · [ Σ_k w̃_k(t) · P_k(c,p) − λ_c · F(p) ]
   u_k = w_k · r_k · exp(−(t_ref − t_k)² / 2σ_t²),  w̃_k = u_k / Σu,  signal gate Σu ≥ τ_signal
   λ_c, Min_c, Margin_c from the command's risk tier (safe / high).                              */

const TIER_LABEL: Record<string, string> = { safe: "Safe", high: "High risk", default: "Default" };
const SUB: Record<string, string> = { voice: "voice", gesture: "hand", gaze: "gaze" };

const MODS = ["voice", "gesture", "gaze"] as const;
const STEP = 0.14;           // seconds between revealed terms ("playing" the equation)

const OUTCOME: Record<string, { label: string; tone: string }> = {
  execute: { label: "Execute", tone: "ok" },
  confirm: { label: "Confirm", tone: "warn" },
  clarify: { label: "Ask", tone: "accent" },
  ignore: { label: "Ignore", tone: "plain" },
};

export function EquationPanel() {
  const d = useStore((s) => s.decision);
  const [open, setOpen] = useState(true);
  const id = d ? `${d.episode ?? ""}-${d.t ?? ""}` : "none";
  return (
    <section className={`glass panel eq ${open ? "" : "collapsed"}`}>
      <header className="panel-head eq-head" onClick={() => setOpen(!open)}>
        <div className="panel-title"><Sigma size={15} /> <span>Fusion engine</span></div>
        <div className="eq-head-right">
          {d && <span className="tiny mono">#{String(d.episode ?? "")}</span>}
          {d && <span className={`chip ${OUTCOME[d.kind]?.tone ?? ""}`}>{OUTCOME[d.kind]?.label ?? d.kind}</span>}
          <ChevronDown size={15} className="eq-chev" />
        </div>
      </header>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div className="eq-body" initial={{ height: 0, opacity: 0 }} animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }} transition={{ duration: 0.35, ease: [0.16, 1, 0.3, 1] }}>
            <Formula d={d} key={`f${id}`} />
            {d ? <Breakdown d={d} key={id} /> : <Idle />}
          </motion.div>
        )}
      </AnimatePresence>
    </section>
  );
}

/* ------------------------------------------------------------------ formula (typeset) */
function Formula({ d }: { d: DecisionEvent | null }) {
  const lit = (i: number) => ({
    initial: { color: "rgba(226,233,245,0.62)" },
    animate: d ? { color: ["rgba(226,233,245,0.62)", "#ffffff", "rgba(236,242,250,0.9)"] } : {},
    transition: { delay: i * STEP, duration: 0.6 },
  });
  return (
    <div className="formula" aria-label="Score of command c on part p equals G toggle times I intent times the sum of time-weighted input probabilities minus the command's lambda times crowding">
      <motion.span {...lit(6)} className="f-score">Score<i>(c,p)</i></motion.span>
      <span className="f-op">=</span>
      <motion.span {...lit(0)}>G<sub>toggle</sub></motion.span>
      <span className="f-op">·</span>
      <motion.span {...lit(0)}>I<sub>intent</sub></motion.span>
      <span className="f-op">·</span>
      <span className="f-br">[</span>
      <motion.span {...lit(2)}><span className="f-sum">Σ</span><sub>k</sub> w̃<sub>k</sub><i>(t)</i> P<sub>k</sub><i>(c,p)</i></motion.span>
      <span className="f-op">−</span>
      <motion.span {...lit(4)}>λ<sub>c</sub> F<i>(p)</i></motion.span>
      <span className="f-br">]</span>
    </div>
  );
}

function Idle() {
  return (
    <div className="eq-idle">
      <div className="eq-idle-pulse" />
      <span>Waiting for a command. Speak, point or look at a part: every decision is computed here live.</span>
    </div>
  );
}

/* ------------------------------------------------------------------ breakdown */
function Row({ i, children, className = "" }: { i: number; children: ReactNode; className?: string }) {
  return (
    <motion.div className={`eq-row ${className}`} initial={{ opacity: 0, y: 6, filter: "blur(4px)" }}
      animate={{ opacity: 1, y: 0, filter: "blur(0px)" }} transition={{ delay: i * STEP, duration: 0.4, ease: [0.16, 1, 0.3, 1] }}>
      {children}
    </motion.div>
  );
}

function Breakdown({ d }: { d: DecisionEvent }) {
  const G = Number(d.gates?.G_toggle ?? 0);
  const I = Number(d.gates?.I_intent ?? 0);
  const intent = d.info?.intent;
  const best = d.best, run = d.runner_up;
  const gatesClosed = G * I === 0;
  const present = MODS.filter((k) => d.info?.evidence?.[k] || (d.weights?.[k] ?? 0) > 0);
  const x = d.extra ?? {};
  const signal = x.signal, sigMin = x.signal_min ?? 0.25;
  const weak = d.reason === "signal too weak";
  const tier = x.tier ?? "default";
  const minC = x.min_score ?? 0.2;
  return (
    <div className="eq-breakdown">
      {/* 1. inputs heard */}
      <Row i={0} className="eq-inputs">
        {d.info?.speech ? <span className="in-chip voice">“{String(d.info.speech)}”</span> : null}
        {d.info?.gesture ? <span className="in-chip gesture">{String(d.info.gesture.label).replace("_", " ")} {Math.round(d.info.gesture.conf * 100)}%</span> : null}
        {d.info?.evidence?.gaze ? <span className="in-chip gaze">gaze</span> : null}
        {!d.info?.speech && !d.info?.gesture && !d.info?.evidence?.gaze && <span className="tiny">no input</span>}
      </Row>

      {/* 2. gates */}
      <Row i={1} className="eq-gates">
        <Gate label="G" sub="toggle" v={G} hint={G ? "system on" : "off: wave or “Hey Nova”"} />
        <Gate label="I" sub="intent" v={I} hint={intent ? `${intent.reason}${intent.prob !== undefined ? ` · p=${fmt(intent.prob)}` : ""}` : ""} />
      </Row>

      {/* 3. weights */}
      {!gatesClosed && (
        <Row i={2} className="eq-weights">
          <div className="eq-label"><span>w̃<sub>k</sub>(t)</span> <span className="tiny">trust × reliability × timing</span></div>
          <div className="wbars">
            {MODS.map((k) => {
              const w = d.weights?.[k] ?? 0;
              const q = d.info?.evidence?.[k]?.quality;
              return (
                <div key={k} className={`wbar ${present.includes(k) ? "" : "absent"}`}>
                  <div className="wbar-top"><span>{MODALITY_LABEL[k]}</span><Num v={w} delay={2 * STEP} /></div>
                  <div className="wbar-track"><motion.i style={{ background: MODALITY_COLOR[k] }} initial={{ width: 0 }}
                    animate={{ width: `${w * 100}%` }} transition={{ delay: 2 * STEP, type: "spring", stiffness: 140, damping: 20 }} /></div>
                  {q !== undefined && (
                    <div className="tiny mono">
                      r {fmt(q)}
                      {x.time_factor?.[k] !== undefined && x.time_factor[k] < 0.995 && (
                        <span className="wbar-dt"> · t×{fmt(x.time_factor[k])}</span>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
          {signal !== undefined && (
            <div className={`signal ${weak ? "short" : "ok"}`}>
              <span className="eq-label">Σu <span className="tiny">signal</span></span>
              <div className="margin-track">
                <motion.i initial={{ width: 0 }} animate={{ width: `${Math.min(1, signal / 1) * 100}%` }}
                  transition={{ delay: 2.5 * STEP, type: "spring", stiffness: 140, damping: 22 }} className={weak ? "short" : "ok"} />
                <span className="margin-mark" style={{ left: `${Math.min(1, sigMin) * 100}%` }} />
              </div>
              <span className="mono eq-margin-num">{fmt(signal)} {weak ? "<" : "≥"} {fmt(sigMin)}</span>
            </div>
          )}
        </Row>
      )}

      {/* 4. candidates */}
      {!gatesClosed && best && (
        <Row i={3} className="eq-cands">
          <Cand c={best} d={d} rank={1} G={G} I={I} />
          {run && <Cand c={run} d={d} rank={2} G={G} I={I} />}
        </Row>
      )}

      {/* 5. margin */}
      {!gatesClosed && best && run && (
        <Row i={5} className="eq-margin">
          <div className="eq-label">lead <span className="tiny">best − runner-up</span></div>
          <div className="margin-track">
            <motion.i initial={{ width: 0 }} animate={{ width: `${Math.min(1, d.lead / 0.5) * 100}%` }}
              transition={{ delay: 5 * STEP, type: "spring", stiffness: 140, damping: 22 }}
              className={d.lead >= d.margin ? "ok" : "short"} />
            <span className="margin-mark" style={{ left: `${Math.min(1, d.margin / 0.5) * 100}%` }} />
          </div>
          <span className="mono eq-margin-num">{fmt(d.lead)} {d.lead >= d.margin ? "≥" : "<"} {fmt(d.margin)}</span>
        </Row>
      )}

      {/* 6. outcome */}
      <Row i={6} className={`eq-outcome tone-${OUTCOME[d.kind]?.tone ?? "plain"}`}>
        <span className="eq-outcome-kind">{OUTCOME[d.kind]?.label ?? d.kind}</span>
        <span className="eq-outcome-what">{best && d.kind !== "ignore" ? phrase(best.command, best.target, best.target_name) : ""}
          {best && <span className={`tier-chip t-${tier}`}>{TIER_LABEL[tier] ?? tier} · Min {fmt(minC)} · Margin {fmt(x.required_margin ?? d.margin)}</span>}
        </span>
        <span className="eq-outcome-why">{weak ? "signal too weak: say or show it again" : d.reason}</span>
      </Row>
    </div>
  );
}

function Gate({ label, sub, v, hint }: { label: string; sub: string; v: number; hint: string }) {
  return (
    <div className={`gate ${v ? "open" : "closed"}`}>
      <span className="gate-sym">{label}<sub>{sub}</sub></span>
      <span className="gate-val mono">{v ? 1 : 0}</span>
      <span className="gate-hint">{hint}</span>
    </div>
  );
}

function Cand({ c, d, rank, G, I }: { c: CandidateScore; d: DecisionEvent; rank: number; G: number; I: number }) {
  const parts = MODS.map((k) => ({ k, v: (d.weights?.[k] ?? 0) * (c.p?.[k] ?? 0), p: c.p?.[k] }));
  const sum = parts.reduce((a, b) => a + b.v, 0);
  const fr = d.lambda * c.friction;
  const delay = (3 + (rank - 1) * 0.6) * STEP;
  return (
    <div className={`cand rank-${rank}`}>
      <div className="cand-top">
        <span className="cand-rank mono">{rank === 1 ? "best" : "2nd"}</span>
        <span className="cand-name">{phrase(c.command, c.target, c.target_name)}</span>
        <Num v={c.score} delay={delay + STEP} className="cand-score" />
      </div>
      <div className="cand-bar">
        {parts.map(({ k, v }) => (
          <motion.i key={k} style={{ background: MODALITY_COLOR[k] }} initial={{ width: 0 }} animate={{ width: `${v * 100}%` }}
            transition={{ delay, type: "spring", stiffness: 130, damping: 20 }} />
        ))}
        {fr > 0.0005 && <motion.b initial={{ width: 0 }} animate={{ width: `${fr * 100}%` }} transition={{ delay: delay + STEP, duration: 0.4 }} />}
      </div>
      <div className="cand-terms mono">
        {parts.map(({ k, p }) => (
          <span key={k} style={{ color: p !== undefined ? MODALITY_COLOR[k] : undefined }} className={p === undefined ? "absent" : ""}>
            P<sub>{SUB[k]}</sub> {fmt(p)}
          </span>
        ))}
        <span className="fric">−λ<sub>c</sub>F {fmt(fr, 3)}</span>
      </div>
      {G * I !== 1 && <div className="tiny">× gates = 0</div>}
      <span className="sr-only">{fmt(sum)}</span>
    </div>
  );
}

/* count-up number */
function Num({ v, delay = 0, className = "" }: { v: number; delay?: number; className?: string }) {
  const ref = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ctl = animate(0, v, { delay, duration: 0.7, ease: [0.16, 1, 0.3, 1], onUpdate: (x) => { el.textContent = x.toFixed(2); } });
    return () => ctl.stop();
  }, [v, delay]);
  return <span ref={ref} className={`mono ${className}`}>0.00</span>;
}
