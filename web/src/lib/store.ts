import { create } from "zustand";
import type {
  AnyEvent, AssistantEvent, Catalog, DecisionEvent, LiveState, PreflightItem, WorkOrder,
} from "./types";

export interface Transcript { text: string; intent: string; latency_ms?: number; t: number }
/** Live words while the user is still speaking (rough; replaced by the final transcript). */
export interface Partial_ { text: string; t: number }
export interface Toast { id: number; level: string; text: string; t: number }
export interface Bubble {
  id: string;
  kind: "answer" | "proactive";
  text: string;
  question?: string;
  topic?: string;
  priority?: number;
  done: boolean;
  t: number;
}

type Listener = (ev: AnyEvent, replay: boolean) => void;

export type Screen = "start" | "main" | "faceid" | "calibrate" | "onboard" | "test" | "record";
export interface Ui {
  screen: Screen;
  xray: boolean;
  labels: boolean;
  tts: boolean;
  ttsSpeaking: boolean;
  pipBig: boolean;
  /** Face ID started from the onboarding sheet: continue into the gesture tutorial afterwards. */
  onboarding: boolean;
}

interface Store {
  connected: boolean;
  catalog: Catalog | null;
  preflight: Record<string, PreflightItem>;
  work: WorkOrder | null;
  live: LiveState | null;
  decision: DecisionEvent | null;
  decisions: DecisionEvent[];
  transcript: Transcript | null;
  partial: Partial_ | null;
  /** performance.now() of the last "Hey Nova" / orb tap */
  wakeAt: number;
  bubble: Bubble | null;
  toasts: Toast[];
  lastAction: { message: string; ok: boolean; t: number } | null;
  uiTargets: number;
  ui: Ui;
  setConnected: (c: boolean) => void;
  setUi: (p: Partial<Ui>) => void;
}

export const useStore = create<Store>((set) => ({
  connected: false,
  catalog: null,
  preflight: {},
  work: null,
  live: null,
  decision: null,
  decisions: [],
  transcript: null,
  partial: null,
  wakeAt: 0,
  bubble: null,
  toasts: [],
  lastAction: null,
  uiTargets: 0,
  ui: { screen: "start", xray: false, labels: true, tts: true, ttsSpeaking: false, pipBig: false, onboarding: false },
  setConnected: (c) => set({ connected: c }),
  setUi: (p) => set((s) => ({ ui: { ...s.ui, ...p } })),
}));

// ------------------------------------------------------------------ socket
const listeners = new Set<Listener>();
export function onEvent(fn: Listener): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

let sock: WebSocket | null = null;
let toastId = 0;

export function send(msg: Record<string, unknown>): void {
  if (sock && sock.readyState === WebSocket.OPEN) sock.send(JSON.stringify(msg));
}

function handleEvent(ev: AnyEvent, replay: boolean): void {
  const s = useStore.getState();
  const now = performance.now();
  switch (ev.type) {
    case "decision": {
      const d = ev as unknown as DecisionEvent;
      useStore.setState({ decision: d, decisions: [...s.decisions.slice(-19), d] });
      break;
    }
    case "workorder":
      useStore.setState({ work: ev as unknown as WorkOrder });
      break;
    case "transcript":
      if (ev.text) useStore.setState({ transcript: { text: String(ev.text), intent: String(ev.intent ?? ""), latency_ms: ev.latency_ms as number, t: now }, partial: null });
      break;
    case "partial":
      if (!replay && ev.text) useStore.setState({ partial: { text: String(ev.text), t: now } });
      break;
    case "wake":
      if (!replay) useStore.setState({ wakeAt: now });
      break;
    case "assistant": {
      const a = ev as unknown as AssistantEvent;
      if (a.state === "thinking" && !a.text) {
        useStore.setState({ bubble: { id: String(a.id), kind: a.kind, text: "", question: a.question, done: false, t: now } });
      } else {
        useStore.setState({
          bubble: { id: String(a.id), kind: a.kind, text: a.text, question: a.question, topic: a.topic,
                    priority: a.priority, done: a.state === "done", t: now },
        });
      }
      break;
    }
    case "action":
      useStore.setState({ lastAction: { message: String(ev.message ?? ""), ok: Boolean(ev.ok), t: now } });
      break;
    case "toast":
      if (!replay) pushToast(String(ev.level ?? "info"), String(ev.text ?? ""));
      break;
    case "mode":
      if (!replay) s.setUi({ screen: ev.mode === "test" ? "test" : s.ui.screen === "test" ? "main" : s.ui.screen });
      break;
    case "preflight":
      useStore.setState({ preflight: { ...s.preflight, [String(ev.key)]: { status: String(ev.status), detail: String(ev.detail ?? "") } } });
      break;
  }
  listeners.forEach((fn) => fn(ev, replay));
}

export function pushToast(level: string, text: string): void {
  const id = ++toastId;
  useStore.setState((st) => ({ toasts: [...st.toasts.slice(-3), { id, level, text, t: performance.now() }] }));
  window.setTimeout(() => useStore.setState((st) => ({ toasts: st.toasts.filter((t) => t.id !== id) })), 4200);
}

export function connect(): void {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const url = `${proto}://${location.host}/ws`;
  let retry = 500;
  const open = () => {
    const ws = new WebSocket(url);
    sock = ws;
    ws.onopen = () => {
      retry = 500;
      useStore.getState().setConnected(true);
    };
    ws.onclose = () => {
      useStore.getState().setConnected(false);
      window.setTimeout(open, retry);
      retry = Math.min(retry * 1.6, 4000);
    };
    ws.onerror = () => ws.close();
    ws.onmessage = (m) => {
      let msg: { type: string; [k: string]: unknown };
      try {
        msg = JSON.parse(m.data);
      } catch {
        return;
      }
      if (msg.type === "state") {
        useStore.setState({ live: msg.state as LiveState });
      } else if (msg.type === "event") {
        handleEvent(msg.event as AnyEvent, false);
      } else if (msg.type === "hello") {
        useStore.setState({
          catalog: msg.catalog as Catalog,
          preflight: (msg.preflight as Record<string, PreflightItem>) ?? {},
          work: msg.workorder as WorkOrder,
          live: msg.state as LiveState,
        });
        for (const ev of (msg.recent as AnyEvent[]) ?? []) handleEvent(ev, true);
      }
    };
  };
  open();
}

// ------------------------------------------------------------------ REST
export async function api<T = unknown>(path: string, body?: unknown, method?: string): Promise<T | null> {
  try {
    const r = await fetch(`/api/${path}`, {
      method: method ?? (body === undefined ? "GET" : "POST"),
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const j = await r.json().catch(() => null);
    if (!r.ok) {
      const msg = (j && (j.detail || j.message)) || "That didn't work. Please try again.";
      pushToast("warn", String(msg));
      return null;
    }
    return j as T;
  } catch {
    pushToast("warn", "Can't reach the system right now.");
    return null;
  }
}
