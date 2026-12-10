import * as THREE from "three";

/* --------------------------------------------------------------------------
   Engine frame (local): the axis is +Y, the intake at y = 0, the exhaust at y ≈ -3.
   Rings use the lathe convention: angle φ (radians) → (r·sinφ, y, r·cosφ).
   The engine group is rotated so local +Y points to world +X (intake facing right/front).
   -------------------------------------------------------------------------- */

export const AXIAL_SCALE = 1.0;          // backend layout.z (0..2.7) → engine units
export const PHI_OFFSET_DEG = 160;       // puts the faulty parts on the side facing the camera
export const CUT_START_DEG = 250;        // cutaway wedge (engineering-illustration style)
export const CUT_END_DEG = 345;

export const deg = THREE.MathUtils.degToRad;

export function ringPos(r: number, phi: number, y: number): THREE.Vector3 {
  return new THREE.Vector3(r * Math.sin(phi), y, r * Math.cos(phi));
}

export function partPhi(angleDeg: number): number {
  return deg(angleDeg + PHI_OFFSET_DEG);
}

/** Smooth closed/open lathe profile through control points [radius, y]. */
export function lathe(points: [number, number][], segments = 160, cut = false, samples = 96): THREE.LatheGeometry {
  const curve = new THREE.CatmullRomCurve3(points.map(([r, y]) => new THREE.Vector3(r, y, 0)), false, "centripetal", 0.5);
  const pts = curve.getPoints(samples).map((p) => new THREE.Vector2(Math.max(0.0001, p.x), p.y));
  const start = cut ? deg(CUT_END_DEG) : 0;
  const len = cut ? deg(360 - (CUT_END_DEG - CUT_START_DEG)) : Math.PI * 2;
  const g = new THREE.LatheGeometry(pts, segments, start, len);
  g.computeVertexNormals();
  return g;
}

/** Lathe through the exact points (sharp corners: casings, flanges). */
export function latheRaw(points: [number, number][], segments = 160, cut = false): THREE.LatheGeometry {
  const pts = points.map(([r, y]) => new THREE.Vector2(Math.max(0.0001, r), y));
  const start = cut ? deg(CUT_END_DEG) : 0;
  const len = cut ? deg(360 - (CUT_END_DEG - CUT_START_DEG)) : Math.PI * 2;
  const g = new THREE.LatheGeometry(pts, segments, start, len);
  g.computeVertexNormals();
  return g;
}

/** Thin-walled tube section between y0 (front) and y1 (back), optionally cut away. */
export function shell(rOuter: number, rInner: number, y0: number, y1: number, cut = false, segments = 160) {
  return latheRaw([[rInner, y1], [rInner, y0], [rOuter, y0], [rOuter, y1], [rInner, y1]], segments, cut);
}

/* --------------------------------------------------------------------------
   Fan blade: a lofted, twisted, swept airfoil. Built in the blade frame:
   x = radial (span), y = axial, z = tangential. Root at x = rHub.
   -------------------------------------------------------------------------- */
function airfoil(n: number, thickness: number): [number, number][] {
  // NACA-00xx-like symmetric section with a little camber: chordwise u ∈ [0,1]
  const out: [number, number][] = [];
  for (let i = 0; i <= n; i++) {
    const b = (i / n) * Math.PI;
    const u = 0.5 * (1 - Math.cos(b));                 // cosine spacing: fine near the edges
    const t = 5 * thickness * (0.2969 * Math.sqrt(u) - 0.126 * u - 0.3516 * u * u + 0.2843 * u ** 3 - 0.1036 * u ** 4);
    const camber = 0.06 * 4 * u * (1 - u);
    out.push([u, camber + t]);
  }
  for (let i = n - 1; i >= 1; i--) {
    const b = (i / n) * Math.PI;
    const u = 0.5 * (1 - Math.cos(b));
    const t = 5 * thickness * (0.2969 * Math.sqrt(u) - 0.126 * u - 0.3516 * u * u + 0.2843 * u ** 3 - 0.1036 * u ** 4);
    const camber = 0.06 * 4 * u * (1 - u);
    out.push([u, camber - t]);
  }
  return out;
}

export function fanBladeGeometry(rHub = 0.34, rTip = 0.985): THREE.BufferGeometry {
  const spans = 22;
  const sec = airfoil(18, 0.07);
  const ring = sec.length;
  const pos: number[] = [];
  const idx: number[] = [];
  for (let s = 0; s <= spans; s++) {
    const f = s / spans;
    const r = rHub + (rTip - rHub) * f;
    const chord = 0.30 + 0.20 * Math.sin(Math.PI * Math.min(1, f * 1.15)) * (1 - 0.25 * f);   // wide-chord
    const twist = deg(62 - 44 * Math.pow(f, 0.85));     // stagger angle vs the axis
    const sweep = 0.10 * f * f;                          // swept leading edge
    const thick = 1 - 0.75 * f;                          // thick root, thin tip
    for (const [u, v] of sec) {
      const c = (u - 0.35) * chord;                      // pivot at 35 % chord
      const t = v * chord * thick * 0.55;
      // rotate (c along axial -y, t tangential) by the twist
      const ax = -c * Math.cos(twist) - t * Math.sin(twist);
      const tg = -c * Math.sin(twist) + t * Math.cos(twist);
      pos.push(r, ax - sweep, tg);
    }
  }
  for (let s = 0; s < spans; s++) {
    for (let i = 0; i < ring; i++) {
      const a = s * ring + i;
      const b = s * ring + ((i + 1) % ring);
      const c = (s + 1) * ring + i;
      const d = (s + 1) * ring + ((i + 1) % ring);
      idx.push(a, c, b, b, c, d);
    }
  }
  // tip cap
  const tipStart = spans * ring;
  const tipCenter = pos.length / 3;
  let cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < ring; i++) { cx += pos[(tipStart + i) * 3]; cy += pos[(tipStart + i) * 3 + 1]; cz += pos[(tipStart + i) * 3 + 2]; }
  pos.push(cx / ring, cy / ring, cz / ring);
  for (let i = 0; i < ring; i++) idx.push(tipStart + i, tipStart + ((i + 1) % ring), tipCenter);
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

/** A small generic blade for compressor / turbine stages (instanced). */
export function miniBladeGeometry(span: number, chord: number, twistDeg: number): THREE.BufferGeometry {
  const g = new THREE.BoxGeometry(span, chord, chord * 0.12, 1, 1, 1);
  g.translate(span / 2, 0, 0);
  g.rotateX(deg(twistDeg));
  return g;
}

/** Hex bolt head + washer, pointing along +X (radially outward once placed). */
export function boltGeometry(): THREE.BufferGeometry {
  const head = new THREE.CylinderGeometry(0.034, 0.034, 0.03, 6);
  head.rotateZ(Math.PI / 2);
  head.translate(0.02, 0, 0);
  const washer = new THREE.CylinderGeometry(0.044, 0.044, 0.008, 24);
  washer.rotateZ(Math.PI / 2);
  washer.translate(0.004, 0, 0);
  return mergeGeoms([head, washer]);
}

export function mergeGeoms(list: THREE.BufferGeometry[]): THREE.BufferGeometry {
  // tiny merge (positions + normals + index) to avoid pulling in BufferGeometryUtils
  const parts = list.map((g) => (g.index ? g.toNonIndexed() : g));
  let count = 0;
  for (const g of parts) count += g.attributes.position.count;
  const pos = new Float32Array(count * 3);
  const nor = new Float32Array(count * 3);
  let o = 0;
  for (const g of parts) {
    if (!g.attributes.normal) g.computeVertexNormals();
    pos.set(g.attributes.position.array as Float32Array, o * 3);
    nor.set(g.attributes.normal.array as Float32Array, o * 3);
    o += g.attributes.position.count;
  }
  const out = new THREE.BufferGeometry();
  out.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  out.setAttribute("normal", new THREE.BufferAttribute(nor, 3));
  return out;
}
