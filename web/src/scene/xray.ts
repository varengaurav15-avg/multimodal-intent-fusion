import { useFrame } from "@react-three/fiber";
import type * as THREE from "three";
import { useStore } from "../lib/store";

/** Structural (non-selectable) casings fade to a faint ghost in X-ray view. */
export function useXrayFade(materials: THREE.Material[], ghost = 0.06): void {
  useFrame((_, dt) => {
    const on = useStore.getState().ui.xray;
    const k = 1 - Math.exp(-dt * 6);
    for (const m of materials) {
      const target = on ? ghost : 1;
      if (Math.abs(m.opacity - target) < 0.002) continue;
      m.transparent = true;
      m.opacity += (target - m.opacity) * k;
      m.depthWrite = m.opacity > 0.6;
    }
  });
}
