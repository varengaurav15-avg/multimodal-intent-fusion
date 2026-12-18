import { useEffect, useMemo, useRef, type ReactNode } from "react";
import * as THREE from "three";
import { useFrame, type ThreeEvent } from "@react-three/fiber";
import { Select } from "@react-three/postprocessing";
import { useStore, send } from "../lib/store";
import { register, focusRef } from "./registry";
import { STATUS_COLOR } from "./materials";

export interface PartProps {
  id: string;
  /** Materials this part owns (cloned per part), animated for status / selection. */
  materials: THREE.Material[];
  anchor?: [number, number, number];
  radius: number;
  /** Local offset applied in the exploded view. */
  explode?: [number, number, number];
  /** Local offset when the part is removed (it slides out and becomes a ghost). */
  removeOffset?: [number, number, number];
  position?: [number, number, number];
  rotation?: [number, number, number];
  /** Outer casing: fades to a faint ghost in X-ray view so the internals show. */
  shell?: boolean;
  children: ReactNode;
}

const tmp = new THREE.Vector3();
const accent = new THREE.Color("#8fd0ff");
const white = new THREE.Color("#ffffff");

export function Part({ id, materials, anchor = [0, 0, 0], radius, explode = [0, 0, 0], removeOffset = [0, 0, 0],
  position = [0, 0, 0], rotation = [0, 0, 0], shell = false, children }: PartProps) {
  const ref = useRef<THREE.Group>(null);
  const base = useMemo(() => new THREE.Vector3(...position), [position[0], position[1], position[2]]);
  const anchorV = useMemo(() => new THREE.Vector3(...anchor), [anchor[0], anchor[1], anchor[2]]);
  const flash = useRef({ status: "", t: -10 });
  const selected = useStore((s) => s.work?.selected === id);
  const locked = useStore((s) => s.live?.lock?.part === id);

  useEffect(() => {
    if (!ref.current) return;
    for (const m of materials) {
      const pm = m as THREE.MeshPhysicalMaterial;
      pm.transparent = true;
      pm.userData.baseOpacity = pm.opacity ?? 1;
      if (!pm.emissive) pm.emissive = new THREE.Color(0, 0, 0);
    }
    return register({ id, object: ref.current, anchor: anchorV, radius });
  }, [id, materials, anchorV, radius]);

  useFrame((state, dt) => {
    const g = ref.current;
    if (!g) return;
    const st = useStore.getState();
    const status = st.work?.status?.[id] ?? "ok";
    const exploded = Boolean(st.work?.exploded);
    const isSel = st.work?.selected === id;
    const isFocus = focusRef.id === id;
    const isLock = st.live?.lock?.part === id;
    const t = state.clock.elapsedTime;
    if (status !== flash.current.status) {
      if (flash.current.status) flash.current.t = t;      // status changed: flash once
      flash.current.status = status;
    }
    // position: base + exploded + removed
    tmp.copy(base);
    if (exploded) tmp.add(new THREE.Vector3(...explode));
    const removed = status === "removed";
    if (removed) tmp.add(new THREE.Vector3(...removeOffset));
    const k = 1 - Math.exp(-dt * 6);
    g.position.lerp(tmp, k);

    // emissive: fault pulse, selection, focus, status flash
    const since = t - flash.current.t;
    const flashAmt = since < 1.6 ? Math.exp(-since * 2.2) : 0;
    let color = white, intensity = 0;
    if (status === "faulty") {
      color = new THREE.Color(STATUS_COLOR.faulty);
      intensity = 0.55 + 0.45 * (0.5 + 0.5 * Math.sin(t * 3.2));
    }
    if (isFocus && !isSel) { color = accent; intensity = Math.max(intensity, 0.35); }
    if (isLock && !isSel) { color = status === "faulty" ? color : accent; intensity = Math.max(intensity, 0.6); }
    if (isSel) { color = status === "faulty" ? color : accent; intensity = Math.max(intensity, 0.5); }
    if (flashAmt > 0.01) {
      color = new THREE.Color(STATUS_COLOR[status] ?? "#ffffff");
      intensity = Math.max(intensity, 2.2 * flashAmt);
    }
    const targetOpacity = (removed ? 0.16 : 1) * (shell && st.ui.xray && !isSel ? 0.07 : 1);
    for (const m of materials) {
      const pm = m as THREE.MeshPhysicalMaterial;
      pm.emissive.lerp(color, 0.25);
      pm.emissiveIntensity += (intensity - pm.emissiveIntensity) * 0.2;
      pm.opacity += (targetOpacity * (pm.userData.baseOpacity ?? 1) - pm.opacity) * k;
      pm.depthWrite = pm.opacity > 0.6;
    }
  });

  const onClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    send({ type: "command", command: "inspect", target: id });     // touch / mouse fallback
  };
  const onOver = (e: ThreeEvent<PointerEvent>) => {
    e.stopPropagation();
    focusRef.id = id;
    document.body.style.cursor = "pointer";
  };
  const onOut = () => {
    if (focusRef.id === id) focusRef.id = null;
    document.body.style.cursor = "";
  };

  return (
    <group ref={ref} position={position} rotation={rotation} onClick={onClick} onPointerOver={onOver} onPointerOut={onOut}
      userData={{ partId: id }}>
      <Select enabled={selected || locked}>{children}</Select>
    </group>
  );
}
