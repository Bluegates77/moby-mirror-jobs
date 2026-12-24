/* Earshot's live mode (github.com/rjwittams/earshot, Apache 2.0) running Cohere Transcribe 2.0 on the graphics chip.
   The dictations are fed at real speaking speed, exactly as a microphone would, and every update is timed. */
import { openModels, Speech } from './js/engine.js';
import { LiveSession } from './js/live.js';
const RATE = 16000, q = new URLSearchParams(location.search);
const HUB = { q4: 'https://huggingface.co/rjwittams/cohere-transcribe-2-nano-onnx-q4/resolve/main/', 'large-q4': 'https://huggingface.co/rjwittams/cohere-transcribe-2-onnx-q4/resolve/main/' };
const med = (a) => a.slice().sort((x, y) => x - y)[a.length >> 1];
const words = (t) => String(t).toLowerCase().replace(/[^a-z0-9' ]+/g, ' ').split(/\s+/).filter(Boolean);
function align(ref, hyp) {   /* edit distance; returns errors and, per reference word, whether hyp has it */
  const n = ref.length, m = hyp.length, D = Array.from({ length: n + 1 }, (_, i) => { const r = new Int32Array(m + 1); r[0] = i; return r; });
  for (let j = 0; j <= m; j++) D[0][j] = j;
  for (let i = 1; i <= n; i++) for (let j = 1; j <= m; j++) D[i][j] = Math.min(D[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1), D[i - 1][j] + 1, D[i][j - 1] + 1);
  const hit = new Array(n).fill(false); let i = n, j = m;
  while (i > 0 && j > 0) { if (D[i][j] === D[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1)) { if (ref[i - 1] === hyp[j - 1]) hit[i - 1] = true; i--; j--; } else if (D[i][j] === D[i - 1][j] + 1) i--; else j--; }
  return { errors: D[n][m], hit };
}
const load = async (name) => new Float32Array(await (await fetch(name)).arrayBuffer());
window.adapter = async () => { const a = await navigator.gpu?.requestAdapter(); return a ? { vendor: a.info?.vendor, arch: a.info?.architecture, f16: a.features.has('shader-f16'), fallback: !!a.info?.isFallbackAdapter } : null; };
window.run = async (set) => {
  const model = q.get('model'), m = await openModels(q.get('where') || null), t0 = performance.now();
  const asr = await Speech.load(m, { model, dir: HUB[model], device: q.get('device') === 'wasm' ? 'wasm' : 'auto' });
  const out = { model, where: m.where, info: asr.info, adapter: await window.adapter(), loadSecs: +((performance.now() - t0) / 1000).toFixed(1), errors: [], streams: [] };
  console.log('loaded', JSON.stringify({ where: out.where, info: out.info, adapter: out.adapter, secs: out.loadSecs }));
  const first = await load('audio/' + set.streams[0].file), w0 = performance.now();
  await asr.transcribeChunk(first.slice(0, 3 * RATE), { language: 'en' });
  out.firstReadSecs = +((performance.now() - w0) / 1000).toFixed(2);
  let errs = 0, n = 0, lags = [], firsts = [], stops = [], reads = [];
  for (const s of set.streams) {
    const a = await load('audio/' + s.file), shown = [], lat = []; let start = 0, fed = 0;
    const session = new LiveSession(asr, { language: 'en', onUpdate: (u) => {
      if (u.error) out.errors.push(String(u.error));
      shown.push({ at: (performance.now() - start) / 1000, text: u.finals.map((f) => f.text).concat(u.tentative || []).join(' ') });
      if (u.latencyMs) lat.push(u.latencyMs);
    } });
    session.running = true; start = performance.now();
    await new Promise((done) => { const timer = setInterval(() => {
      const due = Math.min(a.length, Math.floor((performance.now() - start) / 1000 * RATE));
      if (due > fed) { session.ingest(a.slice(fed, due)); fed = due; }
      if (fed >= a.length) { clearInterval(timer); done(); }
    }, 50); });
    const stopped = performance.now(), r = await session.stop(); stops.push((performance.now() - stopped) / 1000);
    const final = r.finals.map((f) => f.text).join(' '), ref = words(s.text), al = align(ref, words(final));
    errs += al.errors; n += ref.length; reads.push(...lat);
    /* when each word was spoken: spread evenly inside its sentence (the recordings carry no word times) */
    const spoken = []; for (const u of s.utts) { const w = words(u.text); w.forEach((_, i) => spoken.push(u.start + (u.end - u.start) * (i + 1) / w.length)); }
    const seen = new Array(ref.length).fill(null); for (const sh of shown) align(ref, words(sh.text)).hit.forEach((x, i) => { if (x && seen[i] === null) seen[i] = sh.at; });
    seen.forEach((t, i) => { if (t !== null) lags.push(t - spoken[i]); });
    const f = shown.find((x) => x.text.trim()); if (f) firsts.push(f.at - s.utts[0].start);
    out.streams.push({ final, updates: shown.length });
    console.log('stream', s.file, 'errors', al.errors, '/', ref.length, 'updates', shown.length, 'read median ms', Math.round(med(lat) || 0));
  }
  lags.sort((x, y) => x - y);
  out.live = { wer: +(100 * errs / n).toFixed(2), lagMedian: +med(lags).toFixed(2), lagP90: +lags[Math.floor(lags.length * 0.9)].toFixed(2), firstText: +med(firsts).toFixed(2), afterStop: +med(stops).toFixed(2), readMedianMs: Math.round(med(reads)), wordsSeen: lags.length, words: n };
  console.log('RESULT', JSON.stringify(out.live));
  return out;
};
window.ready = true;
