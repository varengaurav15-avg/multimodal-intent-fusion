import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Camera, Maximize2, Minimize2, ScanFace } from "lucide-react";
import { useStore } from "../lib/store";

/* The operator's camera (bottom-right). Click to enlarge; click again or Esc to dock it back. */
export function CameraPip() {
  const big = useStore((s) => s.ui.pipBig);
  const setUi = useStore((s) => s.setUi);
  const fps = useStore((s) => s.live?.fps ?? 0);
  const face = useStore((s) => Boolean(s.live?.face?.present));
  const hands = useStore((s) => s.live?.hands?.length ?? 0);
  const connected = useStore((s) => s.connected);
  const [ok, setOk] = useState(false);
  const [nonce, setNonce] = useState(0);

  // the MJPEG stream can drop when the server restarts: reconnect quietly
  useEffect(() => {
    if (!connected) setOk(false);
    else setNonce((n) => n + 1);
  }, [connected]);
  // multipart MJPEG doesn't always fire `load`: show the stream after a moment unless it errored
  useEffect(() => {
    const t = window.setTimeout(() => setOk(true), 2500);
    return () => window.clearTimeout(t);
  }, [nonce]);
  useEffect(() => {
    const k = (e: KeyboardEvent) => { if (e.key === "Escape") setUi({ pipBig: false }); };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [setUi]);

  const content = (
    <>
      <img key={nonce} src={`/video.mjpg?n=${nonce}`} alt="" draggable={false} onLoad={() => setOk(true)}
        onError={() => { setOk(false); window.setTimeout(() => setNonce((n) => n + 1), 2000); }}
        style={{ opacity: ok ? 1 : 0 }} />
      {!ok && <div className="pip-wait"><Camera size={20} /><span>Camera starting…</span></div>}
      <div className="pip-chips">
        <span className={`chip ${face ? "ok" : ""}`}><ScanFace size={12} />{face ? "face" : "no face"}</span>
        <span className="chip mono">{hands} hand{hands === 1 ? "" : "s"}</span>
        <span className={`chip mono ${fps && fps < 20 ? "warn" : ""}`}>{fps ? Math.round(fps) : "–"} fps</span>
      </div>
      <span className="pip-expand">{big ? <Minimize2 size={14} /> : <Maximize2 size={14} />}</span>
    </>
  );

  return (
    <>
      <div className="pip-slot">
        {!big && (
          <motion.button layoutId="pip" className="pip glass" onClick={() => setUi({ pipBig: true })}
            transition={{ type: "spring", stiffness: 300, damping: 32 }}>
            {content}
          </motion.button>
        )}
      </div>
      <AnimatePresence>
        {big && (
          <motion.div className="pip-backdrop" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
            onClick={() => setUi({ pipBig: false })}>
            <motion.button layoutId="pip" className="pip glass big" onClick={() => setUi({ pipBig: false })}
              transition={{ type: "spring", stiffness: 300, damping: 32 }}>
              {content}
            </motion.button>
          </motion.div>
        )}
      </AnimatePresence>
    </>
  );
}
