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

function pickVoice(): void {
  if (!synth) return;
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
  if (!synth || !text.trim() || !useStore.getState().ui.tts) return;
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

export function initTts(): void {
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
