import { useEffect, useRef } from "react";
import { send, useStore } from "../lib/store";
import { stopSpeaking } from "../lib/tts";

/* Nova's orb: a small sphere of slowly swirling light (WebGL fragment shader, original design).
   off    grey, small, almost still            (system switched off)
   idle   slow swirl, soft breathing glow
   listen swells with the microphone level      (the user is talking, or "Hey Nova" was heard)
   think  fast swirl with a sweeping ring       (understanding the request / composing an answer)
   speak  pulses with a syllable-like rhythm    (Nova is talking)
   Tap = "Hey Nova" (or stop talking while Nova speaks). */

export type Mode = "off" | "idle" | "listen" | "think" | "speak";

export function modeNow(): Mode {
  const s = useStore.getState();
  if (s.ui.ttsSpeaking) return "speak";
  const live = s.live;
  if (!live) return "off";
  const sp = live.speech;
  if (sp?.awake && !sp.processing) return "listen";
  if ((live.gates?.G_toggle ?? 0) < 0.5 && !sp?.awake) return "off";
  if (sp?.processing || live.assistant?.answering || (s.bubble && !s.bubble.done && s.bubble.kind === "answer")) return "think";
  if (sp?.listening || (sp?.level ?? 0) > 0.35) return "listen";
  return "idle";
}

const VERT = `attribute vec2 p; void main(){ gl_Position = vec4(p, 0.0, 1.0); }`;

const FRAG = `
precision highp float;
uniform vec2 uRes;
uniform float uT, uE, uSat, uPhase, uWake, uThink, uR;

float hash(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float noise(vec2 p){
  vec2 i = floor(p), f = fract(p); vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y);
}
float fbm(vec2 p){ float v = 0.0, a = 0.5; for (int i = 0; i < 4; i++){ v += a * noise(p); p = p * 2.03 + 17.1; a *= 0.5; } return v; }

void main(){
  float m = min(uRes.x, uRes.y);
  vec2 uv = (gl_FragCoord.xy - 0.5 * uRes) / m;          // -0.5 .. 0.5
  float r = length(uv);
  vec2 dir = uv / max(r, 1e-4);
  // the edge breathes and, with energy, ripples
  float wob = (noise(dir * 1.7 + vec2(uT * 0.9, -uT * 0.7)) - 0.5) * (0.012 + 0.05 * uE);
  float R = uR * (1.0 + wob);
  float rr = r / R;
  vec2 p = uv / R;

  float s = uPhase;
  vec2 q = mat2(cos(s), -sin(s), sin(s), cos(s)) * p;
  vec2 w = vec2(fbm(q * 1.5 + vec2(uT * 0.21, 0.0)), fbm(q * 1.5 + vec2(3.1, -uT * 0.17)));
  float n = fbm(q * 1.9 + w * 2.2 + uT * 0.12);

  vec3 c1 = vec3(0.47, 0.74, 1.00);   // ice blue
  vec3 c2 = vec3(0.62, 0.50, 1.00);   // violet
  vec3 c3 = vec3(0.30, 0.90, 0.82);   // teal
  vec3 c4 = vec3(1.00, 0.50, 0.76);   // rose
  vec3 col = mix(c1, c2, smoothstep(0.25, 0.75, w.x));
  col = mix(col, c3, smoothstep(0.50, 0.85, n) * 0.75);
  col = mix(col, c4, smoothstep(0.55, 0.90, w.y) * 0.55);

  // glassy sphere: deep centre, luminous rim, soft highlight
  float sph = sqrt(max(0.0, 1.0 - rr * rr));
  vec3 body = col * (0.55 + 0.65 * n) * (0.62 + 0.38 * (1.0 - sph * 0.6));
  body += mix(c1, vec3(1.0), 0.35) * pow(sph, 3.0) * (0.10 + 0.25 * uE);     // soft inner light
  body += col * smoothstep(0.70, 1.0, rr) * (0.75 + 0.5 * uE);
  body += vec3(1.0) * pow(max(0.0, 1.0 - length(p - vec2(-0.32, 0.40)) * 1.6), 3.0) * 0.30;
  body *= 0.85 + 0.45 * uE + 0.5 * uWake;
  float aa = 1.6 / (R * m);
  float mask = 1.0 - smoothstep(1.0 - aa, 1.0, rr);

  // halo
  float d = max(0.0, r - R);
  float halo = exp(-d * (22.0 - 10.0 * uE - 6.0 * uWake)) * (0.18 + 0.62 * uE + 0.6 * uWake);
  float ang = atan(uv.y, uv.x);
  vec3 hcol = mix(c2, c1, 0.5 + 0.5 * sin(ang + uT * 0.8));
  hcol = mix(hcol, c4, 0.25 + 0.25 * sin(ang * 2.0 - uT * 1.1));

  // thinking: a bright arc sweeping around just outside the sphere
  float ring = exp(-pow((r - R * 1.16) / (0.010 + 0.004 * uE), 2.0));
  float sweep = pow(0.5 + 0.5 * sin(ang - uT * 5.5), 6.0);
  float ringA = ring * sweep * uThink;

  vec3 outc = body * mask + hcol * halo * (1.0 - mask) + hcol * ringA * 1.2;
  float alpha = clamp(mask + halo * (1.0 - mask) + ringA, 0.0, 1.0);
  float g = dot(outc, vec3(0.299, 0.587, 0.114));
  outc = mix(vec3(g) * 0.8, outc, uSat);
  gl_FragColor = vec4(min(outc, vec3(alpha)), alpha);    // premultiplied alpha
}`;

function initGl(cv: HTMLCanvasElement) {
  const gl = cv.getContext("webgl", { premultipliedAlpha: true, alpha: true, antialias: false });
  if (!gl) return null;
  const sh = (type: number, src: string) => {
    const s = gl.createShader(type)!;
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) ?? "shader");
    return s;
  };
  const prog = gl.createProgram()!;
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, VERT));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FRAG));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error("link");
  gl.useProgram(prog);
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, "p");
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  const u = (n: string) => gl.getUniformLocation(prog, n);
  return { gl, uRes: u("uRes"), uT: u("uT"), uE: u("uE"), uSat: u("uSat"), uPhase: u("uPhase"),
           uWake: u("uWake"), uThink: u("uThink"), uR: u("uR") };
}

export function Orb() {
  const cvRef = useRef<HTMLCanvasElement>(null);
  const fbRef = useRef<HTMLDivElement>(null);
  const btnRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    const cv = cvRef.current!;
    let ctx: ReturnType<typeof initGl> = null;
    try { ctx = initGl(cv); } catch { ctx = null; }
    if (!ctx) cv.style.display = "none";
    else if (fbRef.current) fbRef.current.style.display = "none";

    let raf = 0, last = performance.now();
    let energy = 0.05, sat = 1, phase = 0, think = 0, radius = 0.25;
    const fit = () => {
      const r = cv.getBoundingClientRect();
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      cv.width = Math.max(2, Math.round(r.width * dpr));
      cv.height = Math.max(2, Math.round(r.height * dpr));
    };
    fit();
    const ro = new ResizeObserver(fit);
    ro.observe(cv);

    const frame = (now: number) => {
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      const t = now / 1000;
      const st = useStore.getState();
      const mode = modeNow();
      const lvl = st.live?.speech?.level ?? 0;
      const wake = Math.exp(-Math.max(0, now - st.wakeAt) / 450);

      let target = 0.12, spin = 0.18, rTarget = 0.24;
      if (mode === "off") { target = 0.02; spin = 0.05; rTarget = 0.205; }
      else if (mode === "listen") { target = 0.35 + Math.max(0, lvl - 0.25) * 1.2; spin = 0.45 + lvl; rTarget = 0.25 + Math.max(0, lvl - 0.25) * 0.08; }
      else if (mode === "think") { target = 0.45 + 0.08 * Math.sin(t * 4); spin = 1.6; rTarget = 0.245; }
      else if (mode === "speak") {
        const beat = Math.abs(Math.sin(t * 7.1) * Math.sin(t * 2.7 + 1));
        target = 0.5 + 0.35 * beat; spin = 0.7; rTarget = 0.245 + 0.03 * beat;
      } else { target = 0.12 + 0.04 * Math.sin(t * 1.3); rTarget = 0.24 + 0.006 * Math.sin(t * 1.3); }
      const k = 1 - Math.exp(-dt * (mode === "speak" || mode === "listen" ? 12 : 5));
      energy += (Math.min(1, target) - energy) * k;
      radius += (rTarget + 0.025 * wake - radius) * k;
      sat += ((mode === "off" ? 0.15 : 1) - sat) * (1 - Math.exp(-dt * 4));
      think += ((mode === "think" ? 1 : 0) - think) * (1 - Math.exp(-dt * 6));
      phase += dt * spin;

      if (ctx) {
        const { gl } = ctx;
        gl.viewport(0, 0, cv.width, cv.height);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.uniform2f(ctx.uRes, cv.width, cv.height);
        gl.uniform1f(ctx.uT, t % 1000);
        gl.uniform1f(ctx.uE, energy);
        gl.uniform1f(ctx.uSat, sat);
        gl.uniform1f(ctx.uPhase, phase);
        gl.uniform1f(ctx.uWake, wake);
        gl.uniform1f(ctx.uThink, think);
        gl.uniform1f(ctx.uR, radius);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      } else if (fbRef.current) {
        fbRef.current.style.transform = `scale(${(radius / 0.24).toFixed(3)})`;
        fbRef.current.style.filter = `saturate(${sat.toFixed(2)}) brightness(${(0.8 + energy).toFixed(2)})`;
      }
      if (btnRef.current) btnRef.current.dataset.mode = mode;
      raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
    return () => { cancelAnimationFrame(raf); ro.disconnect(); };
  }, []);

  const name = useStore((s) => s.live?.assistant?.name ?? "Nova");
  const tap = () => {
    if (useStore.getState().ui.ttsSpeaking) stopSpeaking();
    else send({ type: "wake" });
  };
  return (
    <button ref={btnRef} className="orb" onClick={tap} aria-label={`Talk to ${name}`} title={`Say “Hey ${name}” or tap`}>
      <canvas ref={cvRef} className="orb-canvas" />
      <div ref={fbRef} className="orb-fallback" />
    </button>
  );
}
