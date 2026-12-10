import { useMemo } from "react";
import { motion } from "motion/react";
import {
  Activity, BadgeCheck, Cog, Droplet, Fan, Glasses, Hand, Lock, Package, Plug, ScanSearch, Thermometer, Warehouse, Wrench,
} from "lucide-react";
import { useStore } from "../lib/store";
import type { Tool } from "../lib/types";

const EMPTY_ARR: never[] = [];

const ICON: Record<string, typeof Wrench> = {
  borescope: ScanSearch, ir_thermometer: Thermometer, multimeter: Activity, fan_lock: Lock, blade_extractor: Fan,
  torque_wrench: Wrench, socket_set: Cog, probe_socket: Plug, gloves: Hand, safety_glasses: Glasses,
  torque_seal: Droplet, anti_seize: Droplet, spare_blade: Package, spare_probe: Package,
};
const KIND_LABEL: Record<string, string> = { tool: "Tools", ppe: "Safety", consumable: "Consumables", spare: "Spares" };
const KIND_ORDER = ["tool", "ppe", "consumable", "spare"];

export function ToolCrib() {
  const tools = useStore((s) => s.catalog?.tools ?? EMPTY_ARR);
  const needed = useStore((s) => s.work?.current_step?.tools ?? EMPTY_ARR);
  const needSet = useMemo(() => new Set(needed), [needed.join(",")]);
  const groups = useMemo(() => KIND_ORDER.map((k) => [k, tools.filter((t) => t.kind === k)] as const).filter(([, l]) => l.length), [tools]);
  const neededTools = tools.filter((t) => needSet.has(t.id));

  return (
    <section className="glass panel crib">
      <header className="panel-head">
        <div className="panel-title"><Warehouse size={15} /> <span>Tool crib</span></div>
        <span className="tiny">{tools.length} items</span>
      </header>
      <BinMap tools={tools} need={needSet} />
      <div className="panel-body scroll">
        {neededTools.length > 0 && (
          <div className="crib-group need">
            <div className="eyebrow">Needed for this step</div>
            {neededTools.map((t) => <ToolRow key={t.id} t={t} need />)}
          </div>
        )}
        {groups.map(([k, list]) => {
          const rest = list.filter((t) => !needSet.has(t.id));
          if (!rest.length) return null;
          return (
            <div key={k} className="crib-group">
              <div className="eyebrow">{KIND_LABEL[k] ?? k}</div>
              {rest.map((t) => <ToolRow key={t.id} t={t} />)}
            </div>
          );
        })}
      </div>
    </section>
  );
}

function ToolRow({ t, need = false }: { t: Tool; need?: boolean }) {
  const I = ICON[t.id] ?? Wrench;
  return (
    <motion.div layout className={`tool ${need ? "need" : ""}`} transition={{ type: "spring", stiffness: 420, damping: 36 }}>
      <span className="tool-icon"><I size={15} /></span>
      <div className="tool-main">
        <div className="tool-name">{t.name}{t.qty > 1 && <span className="tiny"> ×{t.qty}</span>}</div>
        <div className="tool-spec">{t.spec}</div>
      </div>
      <div className="tool-side">
        <span className="bin mono">{t.location}</span>
        {t.calibrated && <span className="cal" title={`Calibrated ${t.calibrated}`}><BadgeCheck size={11} /> cal</span>}
      </div>
    </motion.div>
  );
}

/* A small top-down plan of the crib shelves: bays A–D + S (spares); needed bins light up. */
function BinMap({ tools, need }: { tools: Tool[]; need: Set<string> }) {
  const bays = useMemo(() => {
    const m = new Map<string, Tool[]>();
    for (const t of tools) {
      const bay = t.location.split("-")[0] || "?";
      m.set(bay, [...(m.get(bay) ?? []), t]);
    }
    return [...m.entries()].sort(([a], [b]) => (a === "S" ? 1 : b === "S" ? -1 : a.localeCompare(b)));
  }, [tools]);
  return (
    <div className="binmap">
      {bays.map(([bay, list]) => (
        <div key={bay} className="bay">
          <span className="bay-name mono">{bay}</span>
          <div className="bay-bins">
            {list.sort((a, b) => a.location.localeCompare(b.location)).map((t) => (
              <span key={t.id} className={`bin-cell ${need.has(t.id) ? "lit" : ""}`} title={`${t.location} · ${t.name}`} />
            ))}
          </div>
        </div>
      ))}
    </div>
  );
}
