import { useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { useFrame } from "@react-three/fiber";
import { useStore } from "../lib/store";
import { Part } from "./Part";
import {
  boltGeometry, deg, fanBladeGeometry, lathe, latheRaw, miniBladeGeometry, partPhi, ringPos, shell,
} from "./geometry";
import * as M from "./materials";
import { useXrayFade } from "./xray";

/* Axial stations (local y; intake at 0, exhaust negative). */
const Y = {
  lip: 0.26, fan: -0.36, fanCaseFront: -0.02, fanCaseBack: -0.92, flange: -0.94, ogv: -0.78,
  nacelleEnd: -1.78, booster: -1.02, hpc1: -1.3, hpc2: -1.46, hpc3: -1.62, comb: -1.92,
  hpt: -2.22, lpt: -2.48, exhaust: -2.78, egt: -2.36, harness: -1.9, vib: -0.72,
};
const EXPLODE: Record<string, number> = {
  spinner: 0.9, fan: 0.6, inlet: 1.25, fanCase: 0.25, booster: -0.05, hpc: -0.3, comb: -0.55, hpt: -0.8,
  lpt: -1.05, exhaust: -1.4, turbineCase: -0.8,
};

const NBLADE = 18, NBOLT = 12, NEGT = 4, NCONN = 6;

function useMat(make: () => THREE.Material) {
  return useMemo(make, []);    // eslint-disable-line react-hooks/exhaustive-deps
}

/* ------------------------------------------------------------------ fan */
function FanBlade({ i }: { i: number }) {
  const id = `blade_${i}`;
  const geo = useMemo(() => fanBladeGeometry(), []);
  const mat = useMat(M.titanium);
  const phi = partPhi((360 * (i - 1)) / NBLADE);
  const out = ringPos(0.75, phi, 0);                       // removal: slide out radially
  return (
    <Part id={id} materials={[mat]} radius={0.16} anchor={[0.68 * Math.sin(phi), 0, 0.68 * Math.cos(phi)]}
      position={[0, Y.fan, 0]} explode={[out.x * 0.12, EXPLODE.fan, out.z * 0.12]} removeOffset={[out.x * 0.9, 0.55, out.z * 0.9]}>
      <mesh geometry={geo} material={mat} rotation={[0, phi - Math.PI / 2, 0]} castShadow receiveShadow />
    </Part>
  );
}

function Spinner() {
  const geo = useMemo(() => lathe([[0.0001, 0.16], [0.08, 0.13], [0.2, 0.0], [0.3, -0.2], [0.35, -0.42], [0.35, -0.52]], 96), []);
  const mat = useMat(M.graphite);
  const swirl = useMemo(() => {
    // a painted swirl marking (common on real spinners, generic)
    const pts: THREE.Vector3[] = [];
    for (let k = 0; k <= 60; k++) {
      const f = k / 60;
      const y = 0.15 - f * 0.5;
      const r = Math.min(0.35, 0.02 + f * 0.36) + 0.002;
      const a = f * Math.PI * 1.4;
      pts.push(new THREE.Vector3(r * Math.sin(a), y, r * Math.cos(a)));
    }
    return new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 80, 0.007, 6, false);
  }, []);
  const swirlMat = useMat(() => new THREE.MeshPhysicalMaterial({ color: "#f2f4f7", roughness: 0.3, clearcoat: 1 }));
  return (
    <Part id="spinner" materials={[mat, swirlMat]} radius={0.3} anchor={[0, -0.12, 0]} position={[0, Y.fan + 0.2, 0]}
      explode={[0, EXPLODE.spinner, 0]} removeOffset={[0, 0.7, 0]}>
      <mesh geometry={geo} material={mat} castShadow />
      <mesh geometry={swirl} material={swirlMat} />
    </Part>
  );
}

function FanHub() {
  const geo = useMemo(() => latheRaw([[0.2, 0.0], [0.36, 0.0], [0.38, -0.2], [0.42, -0.5], [0.2, -0.5]], 96), []);
  const mat = useMat(M.brushedAluminium);
  const g = useRef<THREE.Group>(null);
  useFrame((_, dt) => {
    if (!g.current) return;
    const ex = useStore.getState().work?.exploded;
    g.current.position.y += ((ex ? EXPLODE.fan : 0) + Y.fan - 0.1 - g.current.position.y) * (1 - Math.exp(-dt * 6));
  });
  return (
    <group ref={g} position={[0, Y.fan - 0.1, 0]}>
      <mesh geometry={geo} material={mat} receiveShadow />
    </group>
  );
}

function FanCase() {
  const geo = useMemo(() => shell(1.045, 1.0, Y.fanCaseFront, Y.fanCaseBack, true), []);
  const flange = useMemo(() => shell(1.1, 1.0, Y.flange + 0.03, Y.flange - 0.03, true), []);
  const ribs = useMemo(() => {
    const out: THREE.BufferGeometry[] = [];
    for (const y of [-0.22, -0.48, -0.7]) out.push(shell(1.065, 1.04, y + 0.012, y - 0.012, true));
    return out;
  }, []);
  const mat = useMat(M.brushedAluminium);
  return (
    <Part id="fan_case" shell materials={[mat]} radius={0.35} anchor={[ringPos(1.05, deg(300), 0).x, -0.45, ringPos(1.05, deg(300), 0).z]}
      explode={[0, EXPLODE.fanCase, 0]}>
      <mesh geometry={geo} material={mat} castShadow receiveShadow />
      <mesh geometry={flange} material={mat} castShadow />
      {ribs.map((r, k) => <mesh key={k} geometry={r} material={mat} />)}
    </Part>
  );
}

function Bolt({ i }: { i: number }) {
  const geo = useMemo(() => boltGeometry(), []);
  const mat = useMat(M.steel);
  const phi = partPhi((360 * (i - 1)) / NBOLT + 15);
  const p = ringPos(1.1, phi, Y.flange);
  const dir = ringPos(1, phi, 0);
  return (
    <Part id={`bolt_${i}`} materials={[mat]} radius={0.05} position={[p.x, p.y, p.z]}
      explode={[0, EXPLODE.fanCase, 0]} removeOffset={[dir.x * 0.25, 0, dir.z * 0.25]}>
      <mesh geometry={geo} material={mat} rotation={[0, phi - Math.PI / 2, 0]} castShadow />
    </Part>
  );
}

/** Outlet guide vanes: the static vanes behind the fan (decorative). */
function OGVs() {
  const n = 40;
  const ref = useRef<THREE.InstancedMesh>(null);
  const geo = useMemo(() => miniBladeGeometry(0.44, 0.16, 12), []);
  const mat = useMat(M.darkSteel);
  useLayoutEffect(() => {
    const m = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3(1, 1, 1);
    for (let k = 0; k < n; k++) {
      const phi = (k / n) * Math.PI * 2;
      const p = ringPos(0.565, phi, Y.ogv);
      q.setFromEuler(new THREE.Euler(0, phi - Math.PI / 2, 0));
      m.compose(p, q, s);
      ref.current!.setMatrixAt(k, m);
    }
    ref.current!.instanceMatrix.needsUpdate = true;
  }, []);
  return <instancedMesh ref={ref} args={[geo, mat, n]} castShadow />;
}

/* ------------------------------------------------------------------ nacelle */
function Nacelle() {
  // inlet cowl: the lip section (a part); fan cowl: the rest (structure)
  const lipGeo = useMemo(() => lathe([[1.06, Y.lip], [1.0, Y.lip - 0.05], [0.985, Y.lip - 0.18], [1.0, -0.06],
    [1.06, -0.06], [1.17, -0.02], [1.15, Y.lip - 0.06], [1.1, Y.lip + 0.005], [1.06, Y.lip]], 160, true, 120), []);
  const lipInner = useMemo(() => lathe([[1.0, Y.lip - 0.04], [0.982, Y.lip - 0.17], [1.0, -0.05]], 160, true, 40), []);
  const cowlGeo = useMemo(() => lathe([[1.17, -0.02], [1.2, -0.35], [1.2, -0.8], [1.16, -1.3], [1.07, Y.nacelleEnd],
    [1.04, Y.nacelleEnd + 0.02], [1.05, -1.0], [1.05, -0.02]], 160, true, 120), []);
  const lipMat = useMat(M.composite);
  const lipInnerMat = useMat(M.polishedLip);
  const cowlMat = useMat(M.composite);
  useXrayFade([cowlMat]);
  const g = useRef<THREE.Group>(null);
  useFrame((_, dt) => {
    if (!g.current) return;
    const ex = useStore.getState().work?.exploded;
    g.current.position.y += ((ex ? 0.5 : 0) - g.current.position.y) * (1 - Math.exp(-dt * 5));
  });
  return (
    <>
      <Part id="inlet_cowl" shell materials={[lipMat, lipInnerMat]} radius={0.35}
        anchor={[ringPos(1.12, deg(200), 0).x, Y.lip - 0.1, ringPos(1.12, deg(200), 0).z]} explode={[0, EXPLODE.inlet, 0]}>
        <mesh geometry={lipGeo} material={lipMat} castShadow receiveShadow />
        <mesh geometry={lipInner} material={lipInnerMat} />
      </Part>
      <group ref={g}>
        <mesh geometry={cowlGeo} material={cowlMat} castShadow receiveShadow />
      </group>
    </>
  );
}

/* ------------------------------------------------------------------ core */
function Stage({ id, y, rHub, span, n, chord, twist, tint, explode, radius }: {
  id: string; y: number; rHub: number; span: number; n: number; chord: number; twist: number; tint?: boolean;
  explode: number; radius: number;
}) {
  const ref = useRef<THREE.InstancedMesh>(null);
  const blade = useMemo(() => {
    const g = miniBladeGeometry(span, chord, twist);
    return tint ? M.heatTint(g, chord / 2, -chord / 2) : g;
  }, [span, chord, twist, tint]);
  const disk = useMemo(() => latheRaw([[rHub * 0.35, 0.05], [rHub, 0.06], [rHub, -0.06], [rHub * 0.35, -0.05]], 64), [rHub]);
  const bladeMat = useMat(() => (tint ? M.inconel() : M.titanium()));
  const diskMat = useMat(tint ? M.darkSteel : M.brushedAluminium);
  useLayoutEffect(() => {
    const m = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3(1, 1, 1);
    for (let k = 0; k < n; k++) {
      const phi = (k / n) * Math.PI * 2;
      q.setFromEuler(new THREE.Euler(0, phi - Math.PI / 2, 0));
      m.compose(ringPos(rHub, phi, 0), q, s);
      ref.current!.setMatrixAt(k, m);
    }
    ref.current!.instanceMatrix.needsUpdate = true;
  }, [n, rHub]);
  const a = ringPos(rHub + span * 0.6, deg(300), 0);
  return (
    <Part id={id} materials={[bladeMat, diskMat]} radius={radius} anchor={[a.x, 0, a.z]} position={[0, y, 0]}
      explode={[0, explode, 0]} removeOffset={[0, 0, 0.0]}>
      <instancedMesh ref={ref} args={[blade, bladeMat, n]} castShadow />
      <mesh geometry={disk} material={diskMat} />
    </Part>
  );
}

function Combustor() {
  const geo = useMemo(() => M.heatTint(lathe([[0.3, 0.12], [0.38, 0.14], [0.44, 0.06], [0.45, -0.08], [0.4, -0.16],
    [0.32, -0.14], [0.28, -0.02], [0.3, 0.12]], 128, true, 80), 0.14, -0.16), []);
  const mat = useMat(M.inconel);
  const nozzleMat = useMat(M.copper);
  const nozzles = useMemo(() => Array.from({ length: 20 }, (_, k) => (k / 20) * Math.PI * 2)
    .filter((phi) => { const d = THREE.MathUtils.radToDeg(phi); return !(d > 250 && d < 345); }), []);
  const a = ringPos(0.42, deg(300), 0);
  return (
    <Part id="combustor" materials={[mat, nozzleMat]} radius={0.16} anchor={[a.x, 0, a.z]} position={[0, Y.comb, 0]}
      explode={[0, EXPLODE.comb, 0]}>
      <mesh geometry={geo} material={mat} castShadow />
      {nozzles.map((phi, k) => {
        const p = ringPos(0.37, phi, 0.15);
        return (
          <mesh key={k} position={[p.x, p.y, p.z]} material={nozzleMat}>
            <cylinderGeometry args={[0.018, 0.018, 0.08, 12]} />
          </mesh>
        );
      })}
    </Part>
  );
}

function Exhaust() {
  const plug = useMemo(() => M.heatTint(lathe([[0.3, 0.06], [0.32, -0.05], [0.28, -0.25], [0.16, -0.45], [0.03, -0.58],
    [0.0001, -0.6]], 96), 0.06, -0.6), []);
  const mat = useMat(M.inconel);
  return (
    <Part id="exhaust" materials={[mat]} radius={0.2} anchor={[0, -0.25, 0.22]} position={[0, Y.exhaust, 0]}
      explode={[0, EXPLODE.exhaust, 0]} removeOffset={[0, -0.6, 0]}>
      <mesh geometry={plug} material={mat} castShadow />
    </Part>
  );
}

/** Core cowl (cut away) + exposed turbine case + core nozzle: structure, not selectable. */
function CoreStructure() {
  const cowl = useMemo(() => lathe([[0.4, -0.86], [0.5, -0.9], [0.56, -1.05], [0.58, -1.5], [0.56, -2.02], [0.54, -2.06]],
    160, true, 80), []);
  const tcase = useMemo(() => M.heatTint(latheRaw([[0.54, -2.04], [0.53, -2.25], [0.52, -2.5], [0.49, -2.68], [0.47, -2.74],
    [0.43, -2.74], [0.45, -2.5], [0.46, -2.04]], 160, true), -2.04, -2.74), []);
  const shaftGeo = useMemo(() => new THREE.CylinderGeometry(0.09, 0.09, 1.9, 32), []);
  const cowlMat = useMat(M.compositeInner);
  const caseMat = useMat(M.inconel);
  const shaftMat = useMat(M.steel);
  useXrayFade([cowlMat, caseMat], 0.1);
  const turbine = useRef<THREE.Group>(null);
  const cowlRef = useRef<THREE.Group>(null);
  useFrame((_, dt) => {
    const ex = useStore.getState().work?.exploded;
    const k = 1 - Math.exp(-dt * 6);
    if (turbine.current) turbine.current.position.y += ((ex ? EXPLODE.turbineCase : 0) - turbine.current.position.y) * k;
    if (cowlRef.current) cowlRef.current.position.y += ((ex ? -0.15 : 0) - cowlRef.current.position.y) * k;
  });
  return (
    <>
      <group ref={cowlRef}><mesh geometry={cowl} material={cowlMat} castShadow receiveShadow /></group>
      <group ref={turbine}><mesh geometry={tcase} material={caseMat} castShadow receiveShadow /></group>
      <mesh geometry={shaftGeo} material={shaftMat} position={[0, -1.75, 0]} />
    </>
  );
}

/* ------------------------------------------------------------------ sensors + harness */
function EgtProbe({ i }: { i: number }) {
  const phi = partPhi(90 * (i - 1) + 45);
  const p = ringPos(0.53, phi, Y.egt);
  const body = useMat(M.sensorBody);
  const lead = useMat(M.cable);
  const out = ringPos(1, phi, 0);
  return (
    <Part id={`egt_${i}`} materials={[body, lead]} radius={0.06} position={[p.x, p.y, p.z]}
      explode={[0, EXPLODE.turbineCase, 0]} removeOffset={[out.x * 0.35, 0, out.z * 0.35]} anchor={[out.x * 0.05, 0, out.z * 0.05]}>
      <group rotation={[0, phi, 0]}>
        {/* radial: local +z points outward after the y-rotation */}
        <mesh material={body} position={[0, 0, 0.02]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.03, 0.034, 0.04, 6]} />
        </mesh>
        <mesh material={body} position={[0, 0, 0.075]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.012, 0.012, 0.08, 16]} />
        </mesh>
        <mesh material={lead} position={[0, 0.06, 0.11]} rotation={[0, 0, 0]}>
          <cylinderGeometry args={[0.008, 0.008, 0.14, 8]} />
        </mesh>
      </group>
    </Part>
  );
}

function VibSensor({ i }: { i: number }) {
  const phi = partPhi(180 * (i - 1) + 10);
  const p = ringPos(1.06, phi, Y.vib);
  const body = useMat(M.sensorBody);
  return (
    <Part id={`vib_${i}`} materials={[body]} radius={0.05} position={[p.x, p.y, p.z]} explode={[0, EXPLODE.fanCase, 0]}
      removeOffset={[Math.sin(phi) * 0.25, 0, Math.cos(phi) * 0.25]}>
      <mesh material={body} rotation={[0, phi, 0]}>
        <boxGeometry args={[0.07, 0.05, 0.04]} />
      </mesh>
    </Part>
  );
}

function Connector({ i }: { i: number }) {
  const phi = partPhi(60 * (i - 1));
  const p = ringPos(0.585, phi, Y.harness);
  const shellMat = useMat(M.harnessOrange);
  const metal = useMat(M.steel);
  return (
    <Part id={`conn_${i}`} materials={[shellMat, metal]} radius={0.05} position={[p.x, p.y, p.z]} explode={[0, -0.15, 0]}
      removeOffset={[Math.sin(phi) * 0.2, 0, Math.cos(phi) * 0.2]}>
      <group rotation={[0, phi, 0]}>
        <mesh material={shellMat} position={[0, 0, 0.02]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.032, 0.032, 0.05, 24]} />
        </mesh>
        <mesh material={metal} position={[0, 0, 0.05]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.026, 0.026, 0.016, 24]} />
        </mesh>
      </group>
    </Part>
  );
}

function Harness() {
  // a cable loom ring linking the connectors (decorative)
  const geo = useMemo(() => {
    const curve = new THREE.EllipseCurve(0, 0, 0.6, 0.6, 0, Math.PI * 2, false, 0);
    const pts = curve.getPoints(120).map((p) => new THREE.Vector3(p.x, Y.harness + 0.05, p.y));
    return new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts, true), 200, 0.012, 8, true);
  }, []);
  const mat = useMat(M.cable);
  return <mesh geometry={geo} material={mat} />;
}

/* ------------------------------------------------------------------ assembly */
export function Engine() {
  const spin = useRef<THREE.Group>(null);
  return (
    // local +Y (engine axis) → world +X; centred on the origin
    <group rotation={[0, 0, -Math.PI / 2]} position={[1.3, 0, 0]}>
      <group ref={spin}>
        <Spinner />
        <FanHub />
        {Array.from({ length: NBLADE }, (_, k) => <FanBlade key={k} i={k + 1} />)}
      </group>
      <Nacelle />
      <FanCase />
      <OGVs />
      {Array.from({ length: NBOLT }, (_, k) => <Bolt key={k} i={k + 1} />)}
      {Array.from({ length: 2 }, (_, k) => <VibSensor key={k} i={k + 1} />)}
      <CoreStructure />
      <Stage id="booster" y={Y.booster} rHub={0.3} span={0.2} n={44} chord={0.07} twist={40} explode={EXPLODE.booster} radius={0.14} />
      <Stage id="hpc_1" y={Y.hpc1} rHub={0.27} span={0.16} n={48} chord={0.05} twist={35} explode={EXPLODE.hpc} radius={0.1} />
      <Stage id="hpc_2" y={Y.hpc2} rHub={0.28} span={0.13} n={56} chord={0.045} twist={32} explode={EXPLODE.hpc - 0.08} radius={0.09} />
      <Stage id="hpc_3" y={Y.hpc3} rHub={0.29} span={0.11} n={64} chord={0.04} twist={30} explode={EXPLODE.hpc - 0.16} radius={0.08} />
      <Combustor />
      <Stage id="hpt" y={Y.hpt} rHub={0.3} span={0.13} n={60} chord={0.06} twist={-38} tint explode={EXPLODE.hpt} radius={0.1} />
      <Stage id="lpt" y={Y.lpt} rHub={0.29} span={0.17} n={70} chord={0.055} twist={-30} tint explode={EXPLODE.lpt} radius={0.12} />
      <Exhaust />
      <Harness />
      {Array.from({ length: NCONN }, (_, k) => <Connector key={k} i={k + 1} />)}
      {Array.from({ length: NEGT }, (_, k) => <EgtProbe key={k} i={k + 1} />)}
    </group>
  );
}
