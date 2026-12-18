import { onEvent, send, useStore } from "./store";
import type { AssistantEvent } from "./types";

/* Nova's voice: the browser's speech synthesis. Every spoken span is wrapped in
   {"type":"speaking","on":true|false} so the backend ignores the microphone meanwhile
   (otherwise Whisper would transcribe the app's own voice). */

const synth: SpeechSynthesis | null = typeof window !== "undefined" && "speechSynthesis" in window ? window.speechSynthesis : null;
let voice: SpeechSynthesisVoice | null = null;
let queued = 0;
let current: string | null = null;
let offTimer = 0;

/* Only ONE tab speaks. With two tabs (or a stray test browser) open on the app, each one spoke every
   answer, so Nova was heard twice in two voices. The tab opened or clicked last owns the voice. */
const TAB = Math.random().toString(36).slice(2);
let owner = true;
const chan: BroadcastChannel | null = typeof BroadcastChannel !== "undefined" ? new BroadcastChannel("nova-voice") : null;
function claimVoice(): void {
  owner = true;
  chan?.postMessage({ owner: TAB });
}
if (chan) {
  chan.onmessage = (m: MessageEvent) => {
    if (m.data?.owner && m.data.owner !== TAB) {
      owner = false;
      stopSpeaking();
    }
  };
}

function pickVoice(): void {
  if (!synth || voice) return;                 // keep one voice for the whole session
  const vs = synth.getVoices().filter((v) => v.lang?.toLowerCase().startsWith("en"));
  const prefer = [/natural/i, /aria|jenny|sonia|libby|ava|emma/i, /google uk english female/i, /google us english/i, /zira|hazel|susan/i];
  for (const re of prefer) {
    const v = vs.find((x) => re.test(x.name));
    if (v) { voice = v; return; }
  }
  voice = vs[0] ?? null;
}

function setSpeaking(on: boolean): void {
  window.clearTimeout(offTimer);
  if (on) {
    if (!useStore.getState().ui.ttsSpeaking) {
      useStore.getState().setUi({ ttsSpeaking: true });
      send({ type: "speaking", on: true });
    }
  } else {
    // small grace period: the next sentence usually starts within a few hundred ms
    offTimer = window.setTimeout(() => {
      if (queued > 0 || synth?.speaking) return;
      useStore.getState().setUi({ ttsSpeaking: false });
      send({ type: "speaking", on: false });
    }, 350);
  }
}

export function speak(text: string, id?: string): void {
  if (!synth || !owner || !text.trim() || !useStore.getState().ui.tts) return;
  if (!voice) pickVoice();
  if (id && current && id !== current) stopSpeaking();     // a new answer interrupts the old one
  if (id) current = id;
  const u = new SpeechSynthesisUtterance(text.replace(/\s+/g, " ").trim());
  if (voice) u.voice = voice;
  u.rate = 1.04;
  u.pitch = 1.0;
  queued += 1;
  u.onstart = () => setSpeaking(true);
  const done = () => { queued = Math.max(0, queued - 1); if (queued === 0) setSpeaking(false); };
  u.onend = done;
  u.onerror = done;
  setSpeaking(true);
  synth.speak(u);
}

export function stopSpeaking(): void {
  if (!synth) return;
  if (!queued && !synth.speaking) return;
  queued = 0;
  synth.cancel();
  setSpeaking(false);
}

/* A short, quiet two-note chime when Nova is called ("Hey Nova" or a tap on the orb). Kept soft
   and high so it doesn't disturb the user's sentence that is usually still going on. */
let actx: AudioContext | null = null;
export function chime(): void {
  try {
    actx = actx ?? new AudioContext();
    if (actx.state === "suspended") void actx.resume();
    const t0 = actx.currentTime + 0.01;
    [[1318.5, 0], [1760, 0.085]].forEach(([f, dt]) => {
      const o = actx!.createOscillator();
      const g = actx!.createGain();
      o.type = "sine";
      o.frequency.value = f;
      g.gain.setValueAtTime(0, t0 + dt);
      g.gain.linearRampToValueAtTime(0.05, t0 + dt + 0.012);
      g.gain.exponentialRampToValueAtTime(0.0001, t0 + dt + 0.22);
      o.connect(g).connect(actx!.destination);
      o.start(t0 + dt);
      o.stop(t0 + dt + 0.25);
    });
  } catch {
    /* no audio: the orb still reacts */
  }
}

/** A reminder or timer the user set is due: three soft rising notes, a little louder than the call
    chime because the user may be busy with something else. */
export function reminderChime(): void {
  try {
    actx = actx ?? new AudioContext();
    if (actx.state === "suspended") void actx.resume();
    const t0 = actx.currentTime + 0.01;
    [[880, 0], [1108.7, 0.16], [1318.5, 0.32]].forEach(([f, dt]) => {
      const o = actx!.createOscillator();
      const g = actx!.createGain();
      o.type = "sine";
      o.frequency.value = f;
      g.gain.setValueAtTime(0, t0 + dt);
      g.gain.linearRampToValueAtTime(0.07, t0 + dt + 0.015);
      g.gain.exponentialRampToValueAtTime(0.0001, t0 + dt + 0.45);
      o.connect(g).connect(actx!.destination);
      o.start(t0 + dt);
      o.stop(t0 + dt + 0.5);
    });
  } catch {
    /* no audio: the bubble still shows it */
  }
}

/** Soft "done": an action was carried out (two quiet notes a fifth apart). */
export function doneSound(): void {
  try {
    actx = actx ?? new AudioContext();
    if (actx.state === "suspended") void actx.resume();
    const t0 = actx.currentTime + 0.005;
    [[659.3, 0], [987.8, 0.07]].forEach(([f, dt]) => {
      const o = actx!.createOscillator();
      const g = actx!.createGain();
      o.type = "sine";
      o.frequency.value = f;
      g.gain.setValueAtTime(0, t0 + dt);
      g.gain.linearRampToValueAtTime(0.035, t0 + dt + 0.01);
      g.gain.exponentialRampToValueAtTime(0.0001, t0 + dt + 0.18);
      o.connect(g).connect(actx!.destination);
      o.start(t0 + dt);
      o.stop(t0 + dt + 0.2);
    });
  } catch {
    /* no audio: the status pill still shows it */
  }
}

/** Very short, quiet tick: a part was locked by pointing. */
export function tick(): void {
  try {
    actx = actx ?? new AudioContext();
    if (actx.state === "suspended") void actx.resume();
    const t0 = actx.currentTime + 0.005;
    const o = actx.createOscillator();
    const g = actx.createGain();
    o.type = "sine";
    o.frequency.value = 1150;
    g.gain.setValueAtTime(0, t0);
    g.gain.linearRampToValueAtTime(0.03, t0 + 0.006);
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.07);
    o.connect(g).connect(actx.destination);
    o.start(t0);
    o.stop(t0 + 0.08);
  } catch {
    /* no audio: the ring and the highlight still show it */
  }
}

export function initTts(): void {
  claimVoice();
  window.addEventListener("focus", claimVoice);
  window.addEventListener("pointerdown", claimVoice);
  onEvent((ev, replay) => {
    if (!replay && ev.type === "lock" && ev.part) tick();
    if (!replay && ev.type === "reminder" && (ev as { state?: string }).state === "due") reminderChime();
    if (!replay && ev.type === "action" && ev.ok) doneSound();
  });
  onEvent((ev, replay) => {
    if (replay || ev.type !== "wake") return;
    stopSpeaking();                                  // called while talking: stop and listen
    chime();
  });
  if (!synth) return;
  pickVoice();
  synth.onvoiceschanged = pickVoice;
  onEvent((ev, replay) => {
    if (replay || ev.type !== "assistant") return;
    const a = ev as unknown as AssistantEvent;
    if (a.sentence) speak(a.sentence, String(a.id));
  });
}
