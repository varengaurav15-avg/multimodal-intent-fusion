import { useStore } from "./store";

/** Human names for ids coming from the backend. */
export function partName(id: string | null | undefined): string {
  if (!id) return "";
  const p = useStore.getState().catalog?.parts.find((x) => x.id === id);
  if (p) return p.name;
  return id.replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());
}

export function toolName(id: string): string {
  return useStore.getState().catalog?.tools?.find((t) => t.id === id)?.name ?? id.replace(/_/g, " ");
}

const VERB: Record<string, string> = {
  inspect: "Inspect", remove: "Remove", replace: "Replace", tighten: "Tighten", mark: "Mark",
  explode: "Exploded view", assemble: "Assemble", next_step: "Next step", previous_step: "Previous step",
  complete: "Sign off", undo: "Undo", reset: "Reset",
};
export function verb(cmd: string | null | undefined): string {
  if (!cmd) return "";
  return VERB[cmd] ?? cmd.replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());
}

/** "Remove fan blade 7" */
export function phrase(cmd: string | null | undefined, target: string | null | undefined, targetName?: string | null): string {
  const v = verb(cmd);
  const n = targetName || partName(target);
  // "Fan blade 7" → "fan blade 7", but keep acronyms: "EGT probe 2"
  const lower = /^[A-Z][a-z]/.test(n) ? n.charAt(0).toLowerCase() + n.slice(1) : n;
  return n ? `${v} ${lower}` : v;
}

export const GESTURE_NAMES: Record<string, string> = {
  point: "Point", pinch_drag: "Pinch & drag", swipe_down: "Swipe down", peace: "Peace sign", loop: "Loop",
  swipe_left: "Swipe left", fist: "Fist", wave: "Wave", none: "None", thumbs_up: "Thumbs up", thumbs_down: "Thumbs down",
};

/** Short names shown next to the cursor and in the gesture guide (pinch_drag is used as a tap). */
export const GESTURE_TAG_NAME: Record<string, string> = {
  pinch_drag: "Pinch", swipe_down: "Swipe down", peace: "Peace", loop: "Loop", swipe_left: "Swipe left",
  fist: "Fist", wave: "Wave", thumbs_up: "Thumbs up", thumbs_down: "Thumbs down",
};

export const PREFLIGHT_LABEL: Record<string, string> = {
  camera: "Camera", hands: "Hand tracking", face: "Face tracking", gesture_model: "Gesture model",
  canned_gestures: "Quick gestures", face_id: "Face ID", speech: "Speech", whisper: "Whisper",
  vosk: "Offline speech", llm: "Language model", microphone: "Microphone", engine: "Fusion engine",
  weights: "Input weights", intent_gate: "Intent gate", power: "Power", assistant: "Assistant",
  assistant_brain: "Nova's brain", learning: "Learning from use",
  live_captions: "“Hey Nova” + live captions",
};

export const MODALITY_LABEL: Record<string, string> = { voice: "Voice", gesture: "Gesture", gaze: "Gaze" };
export const MODALITY_COLOR: Record<string, string> = { voice: "#b49bff", gesture: "#8fd0ff", gaze: "#5fe7d8" };

export function fmt(x: number | null | undefined, d = 2): string {
  if (x === null || x === undefined || Number.isNaN(x)) return "–";
  return x.toFixed(d);
}
