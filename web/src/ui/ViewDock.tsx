import type React from "react";
import { Boxes, Hand, Home, Layers, Tag } from "lucide-react";
import { send, useStore } from "../lib/store";
import { viewState } from "../scene/view";

export function ViewDock() {
  const exploded = useStore((s) => Boolean(s.work?.exploded));
  const xray = useStore((s) => s.ui.xray);
  const labels = useStore((s) => s.ui.labels);
  const guide = useStore((s) => s.ui.guide);
  const setUi = useStore((s) => s.setUi);
  return (
    <div className="glass pill dock">
      <DockBtn label="Home view" on={false} onClick={() => { viewState.home(); }}><Home size={16} /></DockBtn>
      <DockBtn label={exploded ? "Assemble" : "Exploded view"} on={exploded}
        onClick={() => send({ type: "command", command: exploded ? "assemble" : "explode" })}><Boxes size={16} /></DockBtn>
      <DockBtn label="X-ray" on={xray} onClick={() => setUi({ xray: !xray })}><Layers size={16} /></DockBtn>
      <DockBtn label="Labels" on={labels} onClick={() => setUi({ labels: !labels })}><Tag size={16} /></DockBtn>
      <DockBtn label="Gesture guide" on={guide} onClick={() => setUi({ guide: !guide })}><Hand size={16} /></DockBtn>
    </div>
  );
}

function DockBtn({ label, on, onClick, children }: { label: string; on: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button className={`dock-btn ${on ? "on" : ""}`} onClick={onClick} aria-label={label} data-tip={label}>
      {children}
    </button>
  );
}
