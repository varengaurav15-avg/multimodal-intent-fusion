import * as THREE from "three";

/* NOTE: never use `anisotropy` here: the procedural meshes have no tangents, it yields NaN pixels and
   Bloom/AO spread those over the whole frame (black screen).
   Physically based materials tuned for a studio "product shot" look under the Lightformer environment. */

export function titanium(): THREE.MeshPhysicalMaterial {
  return new THREE.MeshPhysicalMaterial({
    color: new THREE.Color("#c9d1da"), metalness: 1, roughness: 0.24,
    clearcoat: 0.25, clearcoatRoughness: 0.2,
    side: THREE.DoubleSide,
  });
}

export function composite(): THREE.MeshPhysicalMaterial {
  // nacelle: satin painted composite (warm white), slight clearcoat sheen
  return new THREE.MeshPhysicalMaterial({
    color: new THREE.Color("#b9bec5"), metalness: 0.05, roughness: 0.42,
    clearcoat: 0.6, clearcoatRoughness: 0.3, side: THREE.DoubleSide,
  });
}

export function compositeInner(): THREE.MeshPhysicalMaterial {
  return new THREE.MeshPhysicalMaterial({
    color: new THREE.Color("#3a4049"), metalness: 0.2, roughness: 0.65, side: THREE.DoubleSide,
  });
}

export function brushedAluminium(): THREE.MeshPhysicalMaterial {
  return new THREE.MeshPhysicalMaterial({
    color: new THREE.Color("#a9b1ba"), metalness: 1, roughness: 0.38,
    side: THREE.DoubleSide,
  });
}

export function polishedLip(): THREE.MeshPhysicalMaterial {
  return new THREE.MeshPhysicalMaterial({
    color: new THREE.Color("#dfe5ec"), metalness: 1, roughness: 0.12, side: THREE.DoubleSide,
  });
}

export function graphite(): THREE.MeshPhysicalMaterial {
  return new THREE.MeshPhysicalMaterial({
    color: new THREE.Color("#1d2026"), metalness: 0.55, roughness: 0.3, clearcoat: 1, clearcoatRoughness: 0.08,
  });
}

export function steel(): THREE.MeshPhysicalMaterial {
  return new THREE.MeshPhysicalMaterial({ color: new THREE.Color("#8d949c"), metalness: 1, roughness: 0.3 });
}

export function darkSteel(): THREE.MeshPhysicalMaterial {
  return new THREE.MeshPhysicalMaterial({ color: new THREE.Color("#3b4048"), metalness: 0.9, roughness: 0.45, side: THREE.DoubleSide });
}

/** Turbine-section superalloy: heat-tinted (straw → bronze → blue) along the axis via vertex colours. */
export function inconel(): THREE.MeshPhysicalMaterial {
  return new THREE.MeshPhysicalMaterial({
    color: new THREE.Color("#ffffff"), vertexColors: true, metalness: 1, roughness: 0.33, side: THREE.DoubleSide,
  });
}

export function ceramic(): THREE.MeshPhysicalMaterial {
  return new THREE.MeshPhysicalMaterial({ color: new THREE.Color("#2a2d33"), metalness: 0.3, roughness: 0.55, side: THREE.DoubleSide });
}

export function copper(): THREE.MeshPhysicalMaterial {
  return new THREE.MeshPhysicalMaterial({ color: new THREE.Color("#c98a5a"), metalness: 1, roughness: 0.32 });
}

export function harnessOrange(): THREE.MeshPhysicalMaterial {
  return new THREE.MeshPhysicalMaterial({ color: new THREE.Color("#ff7a1a"), metalness: 0.1, roughness: 0.5, clearcoat: 0.5 });
}

export function sensorBody(): THREE.MeshPhysicalMaterial {
  return new THREE.MeshPhysicalMaterial({ color: new THREE.Color("#b7bdc4"), metalness: 1, roughness: 0.26 });
}

export function cable(): THREE.MeshPhysicalMaterial {
  return new THREE.MeshPhysicalMaterial({ color: new THREE.Color("#2b2f36"), metalness: 0.2, roughness: 0.6 });
}

/** Paint heat-tint vertex colours on a geometry along local y (front y0 → back y1). */
export function heatTint(g: THREE.BufferGeometry, y0: number, y1: number): THREE.BufferGeometry {
  const pos = g.attributes.position;
  const stops = [new THREE.Color("#c8b48f"), new THREE.Color("#a27b55"), new THREE.Color("#6d6478"), new THREE.Color("#5a6f8a")];
  const cols = new Float32Array(pos.count * 3);
  const c = new THREE.Color();
  for (let i = 0; i < pos.count; i++) {
    const f = THREE.MathUtils.clamp((pos.getY(i) - y0) / (y1 - y0), 0, 1) * (stops.length - 1);
    const k = Math.min(stops.length - 2, Math.floor(f));
    c.copy(stops[k]).lerp(stops[k + 1], f - k);
    cols.set([c.r, c.g, c.b], i * 3);
  }
  g.setAttribute("color", new THREE.BufferAttribute(cols, 3));
  return g;
}

/* Status colours shared with the UI (CSS variables use the same hex values). */
export const STATUS_COLOR: Record<string, string> = {
  faulty: "#ff6a5c",
  removed: "#ffb54a",
  replaced: "#5fe7d8",
  serviced: "#5fe7d8",
  marked: "#ffb54a",
  signed_off: "#4fe0a0",
  inspected: "#8fd0ff",
};
