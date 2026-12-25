/* Earshot unchanged (rjwittams/earshot, its own LiveSession), one recording per page load.
   feed=direct: raw 16 kHz samples at speaking speed into the session; feed=mic: its own microphone path (start()). */
import { openModels, Speech } from './js/engine.js';
import { LiveSession } from './js/live.js';
const RATE = 16000, HUB = { nano: 'https://huggingface.co/rjwittams/cohere-transcribe-2-nano-onnx-q4/resolve/main/', large: 'https://huggingface.co/rjwittams/cohere-transcribe-2-onnx-q4/resolve/main/' };
const q = new URLSearchParams(location.search);
const DET = q.get('vad') || '';   // '' the engine as published | 'vad' | 'vadraw' (see h2h.mjs: its loudness rule then asks vadGate instead)
let asr = null, gateCount = null;
async function detector() {
  const mod = await window.mrGateModule(); if (!mod) throw new Error('the speech detector did not load');
  let gate;
  if (DET === 'vad') gate = window.mrGate(mod);
  else { const x = new WebAssembly.Instance(mod, {}).exports; x.reset(); gate = (s) => { new Float32Array(x.memory.buffer, x.frame(), 256).set(s); return x.predict() >= 0.5; }; }
  let carry = new Float32Array(0); const count = { frames: 0, speech: 0 };
  // the session cuts 480 samples at a time, the detector takes 256: a frame is speech if any piece ending in it is
  globalThis.vadGate = (f) => { const d = new Float32Array(carry.length + f.length); d.set(carry); d.set(f, carry.length); let yes = false, i = 0;
    for (; i + 256 <= d.length; i += 256) if (gate(d.subarray(i, i + 256))) yes = true; carry = d.slice(i); count.frames++; if (yes) count.speech++; return yes; };
  return count;
}
window.load = async () => {
  const model = q.get('model') === 'large' ? 'large-q4' : 'q4', m = await openModels(null);
  asr = await Speech.load(m, { model, dir: HUB[q.get('model') === 'large' ? 'large' : 'nano'], device: 'auto' });
  await asr.transcribeChunk(new Float32Array(3 * RATE), { language: 'en' });
  return asr.info;
};
window.one = async (name, secs) => {
  const shown = []; let start = 0;
  if (DET) gateCount = await detector();
  const session = new LiveSession(asr, { language: 'en', onUpdate: (u) => { shown.push({ at: (performance.now() - start) / 1000, text: u.finals.map((f) => f.text).concat(u.tentative || []).join(' ') }); } });
  if (q.get('feed') === 'mic') {
    const p = session.start(); start = performance.now(); await p;
    await new Promise((ok) => setTimeout(ok, secs * 1000 + 800 - (performance.now() - start)));
  } else {
    const a = new Float32Array(await (await fetch(name)).arrayBuffer()); let fed = 0;
    session.running = true; start = performance.now();
    await new Promise((done) => { const t = setInterval(() => { const due = Math.min(a.length, Math.floor((performance.now() - start) / 1000 * RATE)); if (due > fed) { session.ingest(a.slice(fed, due)); fed = due; } if (fed >= a.length) { clearInterval(t); done(); } }, 50); });
  }
  const s0 = performance.now(), r = await session.stop(), stop = (performance.now() - s0) / 1000, final = r.finals.map((f) => f.text).join(' ');
  shown.push({ at: (performance.now() - start) / 1000, text: final });
  return { shown, final, stop, heardSecs: r.audio.length / RATE, gate: gateCount };
};
window.ready = true;
