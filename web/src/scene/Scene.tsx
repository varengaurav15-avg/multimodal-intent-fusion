import { Suspense, useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { AdaptiveDpr, Bvh, CameraControls, ContactShadows, Environment, Lightformer, MeshReflectorMaterial } from "@react-three/drei";
import { Bloom, EffectComposer, N8AO, Outline, Selection, SMAA, ToneMapping, Vignette } from "@react-three/postprocessing";
import { ToneMappingMode } from "postprocessing";
import { Engine } from "./Engine";
import { registry, focusRef } from "./registry";
import { useStore, send } from "../lib/store";
import { labelPositions } from "./labels";
import { viewState } from "./view";

const POST = !location.search.includes("nopost");
const FX_OFF = new Set((new URLSearchParams(location.search).get("fxoff") ?? "").split(","));
const HOME = { pos: new THREE.Vector3(3.55, 1.55, 4.35), target: new THREE.Vector3(-0.05, -0.08, 0) };

/* ------------------------------------------------------------------ studio */
function Studio() {
  return (
    <>
      <color attach="background" args={["#06080c"]} />
      <fog attach="fog" args={["#06080c", 9, 22]} />
      <ambientLight intensity={0.12} />
      <directionalLight position={[4.5, 7, 3.5]} intensity={1.35} castShadow shadow-mapSize={[2048, 2048]}
        shadow-bias={-0.0002} shadow-normalBias={0.02}>
        <orthographicCamera attach="shadow-camera" args={[-5, 5, 5, -5, 0.5, 20]} />
      </directionalLight>
      <spotLight position={[-5, 4, -4]} intensity={18} angle={0.5} penumbra={1} color="#7fb0ff" distance={20} />
      <Environment resolution={512} frames={1} background={false}>
        {/* dim grey studio walls: metals facing away from the softboxes still read as metal, not black holes */}
        <color attach="background" args={["#2a2e35"]} />
        {/* overhead softbox */}
        <Lightformer form="rect" intensity={2.4} color="#ffffff" scale={[12, 4]} position={[0, 7, 0]} rotation-x={Math.PI / 2} />
        {/* tall strip softboxes: long clean reflections on the nacelle and blades */}
        <Lightformer form="rect" intensity={4.5} color="#ffffff" scale={[0.7, 9]} position={[-6, 1.5, 2]} rotation-y={Math.PI / 2.4} />
        <Lightformer form="rect" intensity={3.2} color="#eaf3ff" scale={[0.7, 9]} position={[6, 1.5, 3]} rotation-y={-Math.PI / 2.4} />
        {/* cool rim from behind, warm low fill */}
        <Lightformer form="ring" intensity={2.2} color="#8fb4ff" scale={5} position={[-3, 2, -7]} />
        <Lightformer form="rect" intensity={0.8} color="#ffd9b0" scale={[10, 1.5]} position={[0, -2.5, 5]} rotation-x={-Math.PI / 4} />
        <Lightformer form="circle" intensity={1.2} color="#ffffff" scale={2.5} position={[5, 4, 6]} />
      </Environment>
    </>
  );
}

function Floor() {
  return (
    <group position={[0, -1.62, 0]}>
      <mesh rotation-x={-Math.PI / 2} receiveShadow>
        <planeGeometry args={[40, 40]} />
        <MeshReflectorMaterial blur={[400, 120]} resolution={512} mixBlur={1} mixStrength={18} roughness={0.92}
          depthScale={1.1} minDepthThreshold={0.4} maxDepthThreshold={1.3} color="#0b0e13" metalness={0.55} mirror={0} />
      </mesh>
      <ContactShadows position={[0, 0.005, 0]} opacity={0.75} scale={9} blur={2.4} far={2.5} resolution={512} color="#000000" />
      <GridLines />
    </group>
  );
}

function GridLines() {
  // fine workshop floor markings fading out with distance
  const geo = useMemo(() => {
    const pts: number[] = [];
    for (let i = -10; i <= 10; i++) {
      pts.push(i * 0.8, 0.002, -8, i * 0.8, 0.002, 8);
      pts.push(-8, 0.002, i * 0.8, 8, 0.002, i * 0.8);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
    return g;
  }, []);
  return (
    <lineSegments geometry={geo}>
      <lineBasicMaterial color="#8fd0ff" transparent opacity={0.045} />
    </lineSegments>
  );
}

function Stand() {
  // maintenance stand: two cradles + rails (dark powder-coated steel, safety-yellow accents)
  const mat = useMemo(() => new THREE.MeshPhysicalMaterial({ color: "#23272e", metalness: 0.7, roughness: 0.5 }), []);
  const accent = useMemo(() => new THREE.MeshPhysicalMaterial({ color: "#e8b923", metalness: 0.2, roughness: 0.5 }), []);
  const cradle = useMemo(() => new THREE.TorusGeometry(1.24, 0.035, 12, 64, Math.PI * 0.5), []);
  return (
    <group position={[0, 0, 0]}>
      {[0.7, -1.2].map((x, k) => (
        <group key={k} position={[x, 0, 0]}>
          <mesh geometry={cradle} material={mat} rotation={[0, Math.PI / 2, Math.PI + Math.PI / 4]} castShadow />
          <mesh material={mat} position={[0, -1.32, 0]} castShadow>
            <boxGeometry args={[0.12, 0.6, 1.5]} />
          </mesh>
          <mesh material={accent} position={[0, -1.6, 0.76]}>
            <boxGeometry args={[0.14, 0.04, 0.06]} />
          </mesh>
          <mesh material={accent} position={[0, -1.6, -0.76]}>
            <boxGeometry args={[0.14, 0.04, 0.06]} />
          </mesh>
        </group>
      ))}
      {[0.62, -0.62].map((z, k) => (
        <mesh key={k} material={mat} position={[-0.25, -1.58, z]} castShadow>
          <boxGeometry args={[2.6, 0.07, 0.09]} />
        </mesh>
      ))}
    </group>
  );
}

/* ------------------------------------------------------------------ camera */
function CameraRig() {
  const ref = useRef<CameraControls>(null);
  const selected = useStore((s) => s.work?.selected ?? null);
  const exploded = useStore((s) => s.work?.exploded ?? false);
  const idle = useRef(0);

  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    c.setLookAt(HOME.pos.x, HOME.pos.y, HOME.pos.z, HOME.target.x, HOME.target.y, HOME.target.z, false);
    viewState.home = () => c.setLookAt(HOME.pos.x, HOME.pos.y, HOME.pos.z, HOME.target.x, HOME.target.y, HOME.target.z, true);
    viewState.zoom = (steps) => { void c.dolly(steps * 0.9, true); };            // limited by min/maxDistance
    viewState.rotate = (deg) => { void c.rotate((deg * Math.PI) / 180, 0, true); };
    viewState.tilt = (deg) => { void c.rotate(0, (deg * Math.PI) / 180, true); };   // limited by min/maxPolarAngle
  }, []);

  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    idle.current = 0;
    if (!selected) {
      const d = exploded ? 1.35 : 1;
      c.setLookAt(HOME.pos.x * d, HOME.pos.y * d, HOME.pos.z * d, HOME.target.x - (exploded ? 0.25 : 0), HOME.target.y, HOME.target.z, true);
      return;
    }
    const e = registry.get(selected);
    if (!e) return;
    const p = e.object.localToWorld(e.anchor.clone());
    // Frame the part in context: aim between the engine centre and the part, and stay outside the
    // nacelle (≈1.25 m radius) on the part's side, biased toward the home viewing direction.
    const target = HOME.target.clone().lerp(p, 0.7);
    const radial = new THREE.Vector3(0, p.y, p.z);                 // engine axis is world X
    if (radial.lengthSq() < 1e-4) radial.set(0, 0.3, 1);
    radial.normalize();
    const homeDir = HOME.pos.clone().sub(HOME.target).normalize();
    const dir = radial.multiplyScalar(0.6).add(homeDir.multiplyScalar(0.9)).normalize();
    const dist = THREE.MathUtils.clamp(3.9 + e.radius * 4, 4.0, 5.4);
    const pos = target.clone().add(dir.multiplyScalar(dist));
    c.setLookAt(pos.x, pos.y, pos.z, target.x, target.y, target.z, true);
  }, [selected, exploded]);

  useFrame((state, dt) => {
    const c = ref.current;
    if (!c) return;
    idle.current += dt;
    // a slow, barely-there sway when nobody is driving the camera (keeps the render alive)
    if (idle.current > 6 && !c.active) c.azimuthAngle += Math.sin(state.clock.elapsedTime * 0.12) * 0.00018;
  });

  return (
    <CameraControls ref={ref} makeDefault smoothTime={0.4} minDistance={1.2} maxDistance={9}
      minPolarAngle={0.25} maxPolarAngle={Math.PI * 0.56} dollySpeed={0.6} truckSpeed={0.6}
      onStart={() => { idle.current = 0; }} />
  );
}

/* ------------------------------------------------------------------ projector: parts → screen */
const v = new THREE.Vector3();
const right = new THREE.Vector3();
const ray = new THREE.Raycaster();

function Projector() {
  const { camera, scene, size } = useThree();
  const last = useRef(0);
  const hoverFromHand = useRef<string | null>(null);

  useFrame((state) => {
    camera.updateMatrixWorld();
    right.setFromMatrixColumn(camera.matrixWorld, 0);
    const project = (id: string) => {
      const e = registry.get(id);
      if (!e) return null;
      e.object.updateWorldMatrix(true, false);
      const world = e.object.localToWorld(v.copy(e.anchor));
      const w = world.clone();
      const ndc = world.clone().project(camera);
      const edge = w.clone().addScaledVector(right, e.radius).project(camera);
      const x = (ndc.x + 1) / 2, y = (1 - ndc.y) / 2;
      const r = Math.abs((edge.x - ndc.x) / 2);
      return { id, x, y, r, w, inFront: ndc.z < 1 && ndc.z > -1 };
    };

    // labels follow every frame (cheap: a handful of parts)
    for (const id of labelPositions.ids) {
      const p = project(id);
      if (p) labelPositions.at.set(id, { x: p.x * size.width, y: p.y * size.height, visible: p.inFront });
    }

    const t = state.clock.elapsedTime;
    if (t - last.current < 0.066) return;
    last.current = t;
    const items: { id: string; x: number; y: number; r: number; visible: boolean }[] = [];
    const camPos = camera.position;
    for (const id of registry.keys()) {
      const p = project(id);
      if (!p) continue;
      let visible = p.inFront && p.x > -0.02 && p.x < 1.02 && p.y > -0.02 && p.y < 1.02;
      if (visible) {
        // occlusion: is the first thing the camera sees along this ray the part itself?
        const dir = p.w.clone().sub(camPos);
        const dist = dir.length();
        ray.set(camPos, dir.normalize());
        ray.far = dist + 0.05;
        const hit = ray.intersectObject(scene, true).find((h) => (h.object as THREE.Mesh).isMesh && h.object.visible);
        if (hit) {
          let o: THREE.Object3D | null = hit.object;
          let owner: string | null = null;
          while (o) { if (o.userData?.partId) { owner = o.userData.partId; break; } o = o.parent; }
          visible = owner === id || hit.distance > dist - Math.max(0.08, p.r * 3);
        }
      }
      items.push({ id, x: +p.x.toFixed(4), y: +p.y.toFixed(4), r: +Math.max(0.008, p.r).toFixed(4), visible });
    }
    send({ type: "targets", items });

    // hand cursor / gaze hover highlight (nearest visible part to the cursor)
    const live = useStore.getState().live;
    const hand = live?.hands?.find((h) => h.pointing) ?? null;
    const pt = hand?.cursor ?? live?.gaze ?? null;
    let best: string | null = null;
    if (hand && live?.lock?.hover !== undefined) {
      // pointing: the backend's sticky hover (perception/lock.py StickyHover) so the highlight is the
      // part the lock and the gestures will use, and does not flicker between neighbouring blades
      best = live.lock.hover ?? null;
    } else if (pt) {
      // = perception/lock.py part_under: within the hover radius, the smallest part wins, then the nearest
      let br = Infinity, bd = Infinity;
      for (const it of items) {
        if (!it.visible) continue;
        const d = Math.hypot(it.x - pt[0], it.y - pt[1]);
        const hr = Math.max(Math.min(it.r * 1.8, it.r + 0.03), 0.04);
        const r = Math.round(it.r * 1000) / 1000;
        if (d <= hr && (r < br || (r === br && d < bd))) { br = r; bd = d; best = it.id; }
      }
    }
    if (best !== hoverFromHand.current) {
      if (hoverFromHand.current && focusRef.id === hoverFromHand.current) focusRef.id = null;
      if (best) focusRef.id = best;
      hoverFromHand.current = best;
    }
  });
  return null;
}

/* ------------------------------------------------------------------ smooth scrolling */
/* While a panel scrolls, the 3-D view renders at a lower resolution for a moment (AdaptiveDpr), so the
   GPU has room for the glass blur and the scroll itself; it sharpens again ~0.35 s after the scrolling
   stops (19 Dec, Varun: "scrolling the panels feels stuck"). */
function ScrollCalm() {
  const regress = useThree((s) => s.performance.regress);
  useEffect(() => {
    const onScroll = (e: Event) => {
      const t = e.target as HTMLElement | null;
      if (t && t.closest && t.closest("canvas")) return;      // zooming the engine with the wheel: full quality
      regress();
    };
    document.addEventListener("scroll", onScroll, { capture: true, passive: true });
    document.addEventListener("wheel", onScroll, { capture: true, passive: true });
    return () => {
      document.removeEventListener("scroll", onScroll, { capture: true });
      document.removeEventListener("wheel", onScroll, { capture: true });
    };
  }, [regress]);
  return null;
}

/* ------------------------------------------------------------------ canvas */
export function Scene() {
  return (
    <Canvas shadows dpr={[1, 1.5]} flat gl={{ antialias: false, powerPreference: "high-performance", stencil: false }}
      performance={{ min: 0.5, debounce: 350 }}
      camera={{ fov: 32, near: 0.1, far: 60, position: [HOME.pos.x, HOME.pos.y, HOME.pos.z] }}
      onPointerMissed={() => { focusRef.id = null; }}>
      <Suspense fallback={null}>
        <Studio />
        <Selection>
          <Bvh firstHitOnly>
            <Engine />
            <Stand />
          </Bvh>
          <Floor />
          {POST && <EffectComposer multisampling={0} enableNormalPass={false} autoClear={false}>
            {!FX_OFF.has("ao") ? <N8AO aoRadius={0.5} intensity={2.4} distanceFalloff={0.6} quality="medium" halfRes /> : <></>}
            {!FX_OFF.has("outline") ? <Outline blur edgeStrength={4} pulseSpeed={0} visibleEdgeColor={0xa9dcff} hiddenEdgeColor={0x23425e}
              width={1400} xRay /> : <></>}
            {!FX_OFF.has("bloom") ? <Bloom mipmapBlur luminanceThreshold={0.85} luminanceSmoothing={0.2} intensity={0.7} radius={0.7} /> : <></>}
            <ToneMapping mode={ToneMappingMode.NEUTRAL} />
            <Vignette offset={0.28} darkness={0.62} />
            <SMAA />
          </EffectComposer>}
        </Selection>
        <CameraRig />
        <Projector />
        <AdaptiveDpr />
        <ScrollCalm />
      </Suspense>
    </Canvas>
  );
}
