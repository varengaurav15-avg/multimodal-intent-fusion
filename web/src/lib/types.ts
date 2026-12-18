// Shapes of what the backend sends (docs/BACKEND.md). Kept loose where the backend may grow.

export interface Part {
  id: string;
  name: string;
  group: string;
  part_number: string;
  aliases: string[];
  layout: { angle?: number; z?: number };
  removable: boolean;
  sensor: "temperature" | "vibration" | null;
}

export interface Tool {
  id: string;
  name: string;
  kind: "tool" | "ppe" | "spare" | "consumable";
  spec: string;
  location: string;
  qty: number;
  calibrated: string;
}

export interface CommandInfo {
  name: string;
  needs_target: boolean;
  destructive: boolean;
  operator_only: boolean;
  description: string;
  synonyms: string[];
}

export interface Catalog {
  engine: { model: string; serial: string; note: string };
  parts: Part[];
  commands: CommandInfo[];
  gesture_to_command: Record<string, string>;
  tools: Tool[];
}

export interface Step {
  text: string;
  command: string;
  part: string;
  spec?: string;
  warning?: string;
  tools?: string[];
}

export interface Fault {
  part: string;
  name: string;
  title: string;
  severity: "high" | "medium" | "low";
  finding: string;
  step: number;
  steps: Step[];
  done: boolean;
  task_card: string;
}

export interface Reading {
  value: number;
  unit: string;
  limit: number;
}

export interface WorkOrder {
  id: string;
  status: Record<string, string>;
  faults: Fault[];
  active: string;
  current_step: Step | null;
  exploded: boolean;
  notes: { t: string; part: string; user: string; text: string }[];
  signoffs: { t: string; part: string; user: string; fault: string }[];
  selected: string | null;
  sensors: Record<string, Reading | null>;
  history: { t: string; command: string; part: string | null; user: string; message: string }[];
}

export interface HandView {
  hand: string;
  cursor: [number, number];
  score: number;
  pointing: boolean;
  landmarks: [number, number][];
}

export interface PendingView {
  kind: "confirm" | "clarify" | "ask_target" | "suggest";
  command: string | null;
  options: { command: string; target: string | null; target_name: string | null }[];
  expires_in: number;
  episode: number;
}

export interface UserView {
  id: string;
  name: string;
  role: string;
  verified?: boolean;
  live?: boolean;
  [k: string]: unknown;
}

export interface LiveState {
  t: number;
  fps: number;
  mode: "demo" | "test";
  hands: HandView[];
  face: { present: boolean; yaw?: number | null; pitch?: number | null; blink?: number | null };
  gaze: [number, number] | null;
  gaze_sigma: [number, number] | null;
  gesture_probs: Record<string, Record<string, number>>;
  canned: Record<string, unknown>;
  gates: { G_toggle: number; intent_mode: string };
  user: UserView;
  match_score: number;
  liveness: { prompt: string; index: number; steps: string[] } | null;
  enroll: { progress: Record<string, number>; hint: string } | null;
  calibration: { phase: string; elapsed: number; duration: number } | null;
  recording: { label: string; hand: string; elapsed: number; duration: number } | null;
  speech: { listening: boolean; snr_db: number | null; ready: boolean; level?: number;
            /** an utterance has ended and is being transcribed / understood */
            processing?: boolean;
            /** "Hey Nova" (or a tap on the orb) heard: listening for the request */
            awake?: boolean; wake_word?: boolean };
  episode: { speech: string | null; gesture: string | null } | null;
  pending: PendingView | null;
  /** point-to-lock: the part held by pointing (gestures and "this" act on it), and the part
   *  currently being dwelled on with its progress 0..1 */
  lock?: { part: string | null; dwell: string | null; progress: number; hover?: string | null };
  assistant?: { name: string; answering: boolean; proactive: boolean };
  /** two open hands hold the 3-D view; arming 0..1 = holding still before it grabs */
  grab?: { active: boolean; arming: number };
}

export interface PreflightItem {
  status: "ok" | "warn" | "error" | "loading" | string;
  detail: string;
}

export interface CandidateScore {
  command: string;
  target: string | null;
  target_name?: string;
  p: Record<string, number>;
  friction: number;
  score: number;
  [k: string]: unknown;
}

export interface DecisionEvent {
  type: "decision";
  kind: "execute" | "confirm" | "clarify" | "ignore";
  reason: string;
  best: CandidateScore | null;
  runner_up: CandidateScore | null;
  ranked?: CandidateScore[];
  weights: Record<string, number>;
  gates: Record<string, number>;
  lambda: number;
  margin: number;
  lead: number;
  episode_id?: number;
  info?: {
    speech?: string | null;
    gesture?: { label: string; conf: number; source: string } | null;
    intent?: { value: number; prob: number; reason: string };
    evidence?: Record<string, { quality: number; cmd: Record<string, number> | null; tgt: Record<string, number> | null;
                                /** input time minus the reference moment, s */ dt?: number | null }>;
    [k: string]: unknown;
  };
  extra?: DecisionExtra;
  [k: string]: unknown;
}

export interface DecisionExtra {
  /** u_k = w_k · r_k · time factor (before normalising) */
  u?: Record<string, number>;
  /** Σ u_k and the signal gate threshold τ_signal */
  signal?: number;
  signal_min?: number;
  time_factor?: Record<string, number>;
  sigma_t?: number;
  /** risk tier of the best candidate's command */
  tier?: "safe" | "high" | "default";
  min_score?: number;
  required_margin?: number;
  [k: string]: unknown;
}

export interface AssistantEvent {
  type: "assistant";
  id: number | string;
  kind: "answer" | "proactive";
  state: "thinking" | "partial" | "done" | "acting";
  text: string;
  sentence: string;
  tool?: string;                 // state "acting": the tool the agent is running
  args?: Record<string, unknown>;
  actions?: string[];            // state "done": what the agent did
  question?: string;
  source?: string;
  topic?: string;
  priority?: number;
  suggestion?: { command: string; target: string | null; target_name: string | null } | null;
}

export type AnyEvent = { type: string; t?: number; [k: string]: unknown };
