/* One model, three ways, the same recordings:
   alone  the model is handed each sentence cut by hand (the best it can do; no Earshot at all)
   cut    Earshot's engine, unchanged, cuts the sound as it would live (its own loudness rule)
   vad    the same engine with Earshot's speech detector deciding what is speech
   Cutting is by samples, not by the clock, so feeding faster than real time gives the same pieces as live. */
import { openModels, Speech } from './js/engine.js';
import { LiveSession } from './js/live.js';
import { LiveSession as DetSession } from './js/live_det.js';
const RATE = 16000, HUB = { nano: 'https://huggingface.co/rjwittams/cohere-transcribe-2-nano-onnx-q4/resolve/main/', large: 'https://huggingface.co/rjwittams/cohere-transcribe-2-onnx-q4/resolve/main/' };
let asr = null;
const STYLE = new URLSearchParams(location.search).get('style') || 'verbatim';   // the model's own transcript styles; '+itn' also asks for numbers as digits
const audio = async (file) => new Float32Array(await (await fetch('audio/' + file)).arrayBuffer());
const read = async (a) => (await asr.transcribeChunk(a, { language: 'en', mode: STYLE })).text || '';
window.load = async (model) => {
  const m = await openModels(null);
  asr = await Speech.load(m, { model: model === 'large' ? 'large-q4' : 'q4', dir: HUB[model], device: 'wasm' });
  await read(new Float32Array(3 * RATE));
  return { info: asr.info, isolated: self.crossOriginIsolated, cores: navigator.hardwareConcurrency };
};
window.alone = async (file, utts) => {
  const a = await audio(file), out = [], t0 = performance.now();
  const pieces = utts.length ? utts.map((u) => [u.start, u.end]) : Array.from({ length: Math.floor(a.length / (10 * RATE)) }, (_, i) => [i * 10, i * 10 + 10]);
  for (const [s, e] of pieces) out.push(await read(a.slice(Math.round(s * RATE), Math.round(e * RATE))));
  return { text: out.join(' '), secs: (performance.now() - t0) / 1000, sentSecs: pieces.reduce((t, [s, e]) => t + e - s, 0) };
};
async function detector() {
  const mod = await window.mrGateModule(); if (!mod) throw new Error('the speech detector did not load');
  const gate = window.mrGate(mod); let carry = new Float32Array(0); const count = { frames: 0, speech: 0 };
  globalThis.vadGate = (f) => { const d = new Float32Array(carry.length + f.length); d.set(carry); d.set(f, carry.length); let yes = false, i = 0;
    for (; i + 256 <= d.length; i += 256) if (gate(d.subarray(i, i + 256))) yes = true; carry = d.slice(i); count.frames++; if (yes) count.speech++; return yes; };
  return count;
}
window.cut = async (file, det) => {
  const a = await audio(file), count = det ? await detector() : null, Session = det ? DetSession : LiveSession;
  const session = new Session(asr, { language: 'en', mode: STYLE, onUpdate: () => {} });
  let sent = 0; const commit = session.commit.bind(session); session.commit = (u) => { sent += u.audio.length / RATE; return commit(u); };
  session.nextPartialAt = Infinity;   // no in-between readings: only the pieces that become the final text
  session.running = true; const t0 = performance.now();
  for (let i = 0; i < a.length; i += 1600) session.ingest(a.slice(i, i + 1600));
  const r = await session.stop();
  if (det && !count.frames) throw new Error('the detector was never asked');
  return { text: r.finals.map((f) => f.text).join(' '), secs: (performance.now() - t0) / 1000, sentSecs: sent, gate: count };
};
window.ready = true;
