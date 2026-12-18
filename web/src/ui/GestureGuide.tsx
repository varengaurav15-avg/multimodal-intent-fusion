import { AnimatePresence, motion } from "motion/react";
import { X } from "lucide-react";
import { useStore } from "../lib/store";

/* What each hand gesture does, always one glance away (judges have never seen the system).
   Closed with ×; the hand button in the view dock opens it again. */
const ROWS: [string, string][] = [
  // the four everyone gets right first time come first; the rest are shortcuts
  ["Point and hold", "Lock a part"],
  ["Pinch", "Open a part / press a button"],
  ["Thumbs up / down", "Yes / No"],
  ["Wave", "Wake up"],
  ["Loop (draw a circle)", "Inspect"],
  ["Peace sign", "Mark"],
  ["Swipe down", "Remove (asks first)"],
  ["Swipe left", "Undo"],
  ["Both hands open, hold still", "Hold the engine: pull apart = zoom, move = turn"],
];

export function GestureGuide() {
  const open = useStore((s) => s.ui.guide);
  const setUi = useStore((s) => s.setUi);
  return (
    <AnimatePresence>
      {open && (
        <motion.div className="glass gesture-guide" initial={{ opacity: 0, y: 12, scale: 0.97 }}
          animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, y: 12, scale: 0.97 }}
          transition={{ type: "spring", stiffness: 260, damping: 28 }}>
          <div className="gg-head">
            <span>Hand gestures</span>
            <button className="gg-close" aria-label="Hide gesture guide" onClick={() => setUi({ guide: false })}><X size={14} /></button>
          </div>
          {ROWS.map(([g, what]) => (
            <div key={g} className="gg-row"><span className="gg-g">{g}</span><span className="gg-what">{what}</span></div>
          ))}
          <div className="gg-foot">Or face the screen and say it: “remove this”, “tighten bolt 4”.</div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
