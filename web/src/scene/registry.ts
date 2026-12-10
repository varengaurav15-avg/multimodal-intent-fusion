import * as THREE from "three";

/* Every selectable part registers its object here. The projector reads it ~15×/s to tell the
   backend where each part is on screen (pointing and gaze are matched against these). */

export interface PartEntry {
  id: string;
  object: THREE.Object3D;       // the part's mesh/group (world matrix gives its position)
  anchor: THREE.Vector3;        // local point to project (centre of the part)
  radius: number;               // world-space size for the on-screen radius
}

export const registry = new Map<string, PartEntry>();

export function register(entry: PartEntry): () => void {
  registry.set(entry.id, entry);
  return () => {
    if (registry.get(entry.id) === entry) registry.delete(entry.id);
  };
}

/** Screen-space hover: which part is under the hand cursor / gaze (UI feedback only). */
export const focusRef: { id: string | null } = { id: null };
