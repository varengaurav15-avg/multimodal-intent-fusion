import { useEffect, useRef } from "react";

/* A procedural 21-point hand (MediaPipe landmark order) that loops a demonstration of each gesture.
   Hand space: wrist at the origin, fingers up (+y), unit ≈ palm length. Curl folds each finger's
   segments toward the palm (seen from the front they foreshorten and fold down). */

type V = [number, number];
const OPEN: V[] = [
  [0, 0],
  [-0.35, 0.25], [-0.62, 0.5], [-0.82, 0.72], [-0.97, 0.9],
  [-0.3, 0.95], [-0.36, 1.36], [-0.39, 1.6], [-0.41, 1.82],
  [-0.03, 1.0], [-0.03, 1.46], [-0.03, 1.73], [-0.03, 1.96],
  [0.22, 0.95], [0.26, 1.36], [0.28, 1.6], [0.29, 1.8],
  [0.43, 0.84], [0.51, 1.14], [0.56, 1.34], [0.59, 1.52],
];
const FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];
const BONES: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

interface Pose { curl: number[]; spread?: number; pinch?: number }
interface Frame { pose: Pose; x: number; y: number; rot: number; s: number; trail?: boolean }

function handPoints(p: Pose): V[] {
  const out = OPEN.map((v) => [...v] as V);
  // fingers (index..pinky)
  for (let f = 1; f < 5; f++) {
    const [m, a, b, tip] = FINGERS[f];
    const c = p.curl[f] ?? 0;
    const spread = (p.spread ?? 0) * (f === 1 ? -1 : f === 2 ? 1 : 0) * 0.18;
    let dx = OPEN[tip][0] - OPEN[m][0], dy = OPEN[tip][1] - OPEN[m][1];
    const L = Math.hypot(dx, dy); dx /= L; dy /= L;
    const ca = Math.cos(spread), sa = Math.sin(spread);
    [dx, dy] = [dx * ca - dy * sa, dx * sa + dy * ca];
    const seg = [a, b, tip].map((j, k) => Math.hypot(OPEN[j][0] - OPEN[[m, a, b][k]][0], OPEN[j][1] - OPEN[[m, a, b][k]][1]));
    const ang = [75, 95, 65].map((d) => (d * Math.PI / 180) * c);
    let A = 0, x = out[m][0], y = out[m][1];
    [a, b, tip].forEach((j, k) => {
      A += ang[k];
      x += dx * seg[k] * Math.cos(A);
      y += dy * seg[k] * Math.cos(A);
      out[j] = [x, y];
    });
  }
  // thumb: tuck toward the palm, or pinch onto the index tip
  const tc = p.curl[0] ?? 0;
  const palm: V = [0.02, 0.62];
  for (const [k, j] of [1, 2, 3, 4].entries()) {
    const w = tc * (0.25 + 0.25 * k);
    out[j] = [out[j][0] + (palm[0] - out[j][0]) * w, out[j][1] + (palm[1] - out[j][1]) * w];
  }
  if (p.pinch) {
    const t = out[8];
    const w = p.pinch;
    out[4] = [out[4][0] + (t[0] - out[4][0]) * w, out[4][1] + (t[1] - out[4][1]) * w];
    out[3] = [out[3][0] + (t[0] - 0.12 - out[3][0]) * w * 0.7, out[3][1] + (t[1] - 0.22 - out[3][1]) * w * 0.7];
  }
  return out;
}

const OPEN_POSE: Pose = { curl: [0, 0, 0, 0, 0] };
const ease = (u: number) => 0.5 - 0.5 * Math.cos(Math.PI * Math.max(0, Math.min(1, u)));

function frameAt(g: string, u: number): Frame {
  // u ∈ [0,1): one loop of the demo
  switch (g) {
    case "point": return { pose: { curl: [0.7, 0, 1, 1, 1] }, x: 0, y: -0.05 * Math.sin(u * Math.PI * 2), rot: -0.08, s: 1 + 0.06 * ease(u < 0.5 ? u * 2 : 2 - u * 2) };
    case "peace": return { pose: { curl: [0.8, 0, 0, 1, 1], spread: 1 }, x: 0, y: 0.03 * Math.sin(u * Math.PI * 2), rot: 0, s: 1 };
    case "fist": { const c = ease(u < 0.4 ? u / 0.4 : u > 0.8 ? (1 - u) / 0.2 : 1); return { pose: { curl: [0.85 * c, c, c, c, c] }, x: 0, y: 0, rot: 0, s: 1 - 0.05 * c }; }
    case "loop": { const a = u * Math.PI * 2; return { pose: { curl: [0.7, 0, 1, 1, 1] }, x: 0.42 * Math.cos(a), y: 0.42 * Math.sin(a), rot: -0.08, s: 1, trail: true }; }
    case "pinch_drag": { const p = ease(u / 0.2), m = ease((u - 0.25) / 0.5); return { pose: { curl: [0.35, 0.4, 0.25, 0.3, 0.35], pinch: p * (u < 0.85 ? 1 : 1 - (u - 0.85) / 0.15) }, x: -0.6 + 1.2 * m, y: 0, rot: 0.1, s: 1, trail: u > 0.25 }; }
    case "swipe_down": { const m = ease((u - 0.1) / 0.45); return { pose: OPEN_POSE, x: 0, y: -0.55 + 1.1 * m, rot: Math.PI / 2 * 0.0, s: 1, trail: u > 0.1 && u < 0.7 }; }
    case "swipe_left": { const m = ease((u - 0.1) / 0.45); return { pose: OPEN_POSE, x: 0.65 - 1.3 * m, y: 0, rot: 0.05, s: 1, trail: u > 0.1 && u < 0.7 }; }
    case "wave": return { pose: { curl: [0, 0, 0, 0, 0], spread: 0.5 }, x: 0.18 * Math.sin(u * Math.PI * 4), y: 0, rot: 0.32 * Math.sin(u * Math.PI * 4), s: 1 };
    default: return { pose: { curl: [0.3, 0.25, 0.3, 0.35, 0.4] }, x: 0.15 * Math.sin(u * Math.PI * 2), y: 0.1 * Math.sin(u * Math.PI * 4), rot: 0.1 * Math.sin(u * Math.PI * 2), s: 1 };
  }
}

const PERIOD: Record<string, number> = { point: 1.6, peace: 1.6, fist: 1.8, loop: 1.8, pinch_drag: 2.2, swipe_down: 1.5, swipe_left: 1.5, wave: 1.8 };

export function HandDemo({ gesture, size = 260, hand = "right", playing = true }: { gesture: string; size?: number; hand?: string; playing?: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current!;
    const ctx = cv.getContext("2d")!;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    cv.width = size * dpr; cv.height = size * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const trail: V[] = [];
    let raf = 0;
    const t0 = performance.now();
    const period = PERIOD[gesture] ?? 2;
    const draw = (now: number) => {
      const u = playing ? (((now - t0) / 1000) % period) / period : 0.3;
      const f = frameAt(gesture, u);
      const mirror = hand === "left" ? -1 : 1;     // a left hand is the mirror image (selfie view)
      const sc = size * 0.26 * f.s;
      const cx = size / 2 + f.x * mirror * size * 0.3, cy = size * 0.78 + f.y * size * 0.3;
      const cr = Math.cos(f.rot * mirror), sr = Math.sin(f.rot * mirror);
      const pts = handPoints(f.pose).map(([x, y]) => {
        const xx = x * mirror, yy = -y;
        return [cx + (xx * cr - yy * sr) * sc, cy + (xx * sr + yy * cr) * sc] as V;
      });
      ctx.clearRect(0, 0, size, size);
      // motion trail of the index tip / palm
      const anchor = gesture === "loop" || gesture === "point" ? pts[8] : pts[9];
      if (f.trail) { trail.push(anchor); if (trail.length > 26) trail.shift(); } else if (trail.length) trail.shift();
      if (trail.length > 2) {
        ctx.lineCap = "round";
        for (let i = 1; i < trail.length; i++) {
          ctx.strokeStyle = `rgba(180,155,255,${(i / trail.length) * 0.55})`;
          ctx.lineWidth = 2 + (i / trail.length) * 4;
          ctx.beginPath(); ctx.moveTo(trail[i - 1][0], trail[i - 1][1]); ctx.lineTo(trail[i][0], trail[i][1]); ctx.stroke();
        }
      }
      // palm fill
      ctx.fillStyle = "rgba(143,208,255,0.07)";
      ctx.beginPath();
      [0, 1, 5, 9, 13, 17].forEach((j, k) => (k ? ctx.lineTo(pts[j][0], pts[j][1]) : ctx.moveTo(pts[j][0], pts[j][1])));
      ctx.closePath(); ctx.fill();
      // bones
      ctx.lineCap = "round"; ctx.lineJoin = "round";
      ctx.shadowColor = "rgba(143,208,255,0.8)"; ctx.shadowBlur = 12;
      ctx.strokeStyle = "rgba(214,236,255,0.95)"; ctx.lineWidth = 3.2;
      for (const [a, b] of BONES) { ctx.beginPath(); ctx.moveTo(pts[a][0], pts[a][1]); ctx.lineTo(pts[b][0], pts[b][1]); ctx.stroke(); }
      ctx.shadowBlur = 0;
      for (let i = 0; i < 21; i++) {
        const tip = [4, 8, 12, 16, 20].includes(i);
        ctx.fillStyle = tip ? "#ffffff" : "rgba(143,208,255,0.95)";
        ctx.beginPath(); ctx.arc(pts[i][0], pts[i][1], tip ? 4.2 : 3, 0, Math.PI * 2); ctx.fill();
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [gesture, size, hand, playing]);
  return <canvas ref={ref} style={{ width: size, height: size }} className="hand-demo" />;
}
