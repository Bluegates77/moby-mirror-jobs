/* Runs the site's own speech engine (lib/) on real recordings. Two measurements:
   1. one reading of L seconds of audio, L = 2..24
   2. live dictation replayed on a virtual clock: a reading starts on the audio "heard so far" and the clock moves on by the time that reading really took. */
import * as T from './lib/transformers.web.min.js';
const RATE = 16000, q = new URLSearchParams(location.search);
T.env.allowLocalModels = false; T.env.useWasmCache = false;   /* no engine copy built as a blob: script: the site's policy refuses that (found 2026-12-25) */
T.env.backends.onnx.wasm.wasmPaths = { wasm: new URL('lib/ort-wasm-simd-threaded.wasm', location.href).href, mjs: new URL('lib/ort-wasm-simd-threaded.mjs', location.href).href };   /* our own copy, as the site serves it: its security policy blocks any other */
T.env.backends.onnx.wasm.numThreads = +q.get('threads') || 1; T.env.backends.onnx.wasm.proxy = q.get('proxy') !== '0';
const med = (a) => a.slice().sort((x, y) => x - y)[a.length >> 1];
const words = (t) => String(t).toLowerCase().replace(/[^a-z0-9' ]+/g, ' ').split(/\s+/).filter(Boolean);
function align(ref, hyp) {   /* edit distance; returns errors and, per reference word, whether hyp has it */
  const n = ref.length, m = hyp.length, D = Array.from({ length: n + 1 }, (_, i) => { const r = new Int32Array(m + 1); r[0] = i; return r; }); for (let j = 0; j <= m; j++) D[0][j] = j;
  for (let i = 1; i <= n; i++) for (let j = 1; j <= m; j++) D[i][j] = Math.min(D[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1), D[i - 1][j] + 1, D[i][j - 1] + 1);
  const hit = new Array(n).fill(false); let i = n, j = m; while (i > 0 && j > 0) { if (D[i][j] === D[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1)) { if (ref[i - 1] === hyp[j - 1]) hit[i - 1] = true; i--; j--; } else if (D[i][j] === D[i - 1][j] + 1) i--; else j--; }
  return { errors: D[n][m], hit };
}
const rmsOf = (a, i, n) => { let s = 0; const e = Math.min(a.length, i + n); for (let k = i; k < e; k++) s += a[k] * a[k]; return Math.sqrt(s / Math.max(1, e - i)); };
/* voiced extent of audio[from, to), in 4096-sample blocks, the same rule the site uses (RMS >= th) */
function voice(a, from, to, th) { let first = -1, last = -1; for (let i = from; i < to; i += 4096) if (rmsOf(a, i, Math.min(4096, to - i)) >= th) { if (first < 0) first = i; last = Math.min(to, i + 4096); } return { first, last }; }

/* policies. cfg: step (s of new speech before another reading), pause (s of quiet that closes a stretch), max (s), mode: 'reread' | 'agree' */
async function live(read, audio, cfg) {
  let now = 0, start = 0, ranAt = 0, done = [], cur = '', prev = [], agreed = 0, busy = 0, shown = [], maxS = cfg.max;
  const dur = audio.length / RATE, heard = () => Math.min(audio.length, Math.floor(now * RATE));
  const show = (at) => { const text = done.concat(cfg.mode === 'agree' ? [prev.slice(0, agreed).join(' ')] : [cur]).join(' '); shown.push({ at, text }); };
  while (true) {
    const end = heard(), ended = now >= dur, v = voice(audio, start, end, 0.012), pad = Math.round(0.3 * RATE);
    const quiet = v.last >= 0 ? (end - v.last) / RATE : 0;
    const fresh = v.last >= 0 && ((v.last - ranAt) / RATE >= cfg.step || (quiet >= cfg.pause / 2 && v.last - ranAt >= 0.25 * RATE));
    const closing = v.last >= 0 && (quiet >= cfg.pause || (end - start) / RATE > maxS || ended);
    if (fresh || (closing && v.last - ranAt >= 0.25 * RATE)) {
      const clip = audio.subarray(Math.max(start, v.first - pad), Math.min(end, v.last + pad));
      const t0 = performance.now(), text = await read(clip), took = (performance.now() - t0) / 1000; busy += took;
      const w = text.split(/\s+/).filter(Boolean);
      if (cfg.mode === 'agree') { let k = 0; while (k < w.length && k < prev.length && words(w[k])[0] === words(prev[k])[0]) k++; agreed = Math.max(Math.min(agreed, w.length), k); prev = w; } else cur = text;
      ranAt = v.last; now += took; show(now);
      if (cfg.adapt && end - start > 2 * RATE) maxS = Math.max(4, Math.min(cfg.max, 2.5 / Math.max(0.05, took / ((end - start) / RATE))));
      if (closing) { done.push(text); cur = ''; prev = []; agreed = 0; start = end; ranAt = end; show(now); }
      continue;
    }
    if (closing) { done.push(cfg.mode === 'agree' ? prev.join(' ') : cur); cur = ''; prev = []; agreed = 0; start = end; ranAt = end; show(now); continue; }
    if (ended) break;
    if (v.last < 0 && (end - start) > RATE) start = ranAt = end - Math.round(0.3 * RATE);
    now += 0.1;
  }
  return { final: done.join(' '), finishedAt: now, busy, shown };
}
const POLICIES = {
  site: { step: 0.9, pause: 0.6, max: 24, mode: 'reread', adapt: true },
  quick: { step: 0.5, pause: 0.3, max: 8, mode: 'reread' },
  short: { step: 0.3, pause: 0.25, max: 5, mode: 'reread' },
  agree: { step: 0.5, pause: 0.5, max: 15, mode: 'agree' },
};
/* The real streaming engine (@moonshine-ai/moonshine-wasm): audio goes in as it is "heard"; it keeps its earlier work between passes. Same virtual clock. */
async function liveStream(tr, audio, interval) {
  const st = tr.createStream({ updateInterval: interval }), shown = [], dur = audio.length / RATE; let now = 0, fed = 0, busy = 0;
  const text = (t) => t.lines.map((l) => l.text).join(' '); st.start();
  while (now < dur) {
    const end = Math.min(audio.length, Math.floor(now * RATE)); if (end > fed) { st.addAudio(audio.subarray(fed, end), RATE); fed = end; }
    const t0 = performance.now(), t = st.transcribe(), took = (performance.now() - t0) / 1000; busy += took; const out = text(t);
    if (took > 0.003) { now += took; shown.push({ at: now, text: out }); } else now += 0.05;
  }
  if (audio.length > fed) st.addAudio(audio.subarray(fed), RATE);
  const t0 = performance.now(); st.stop(); const out = text(st.transcribe(1)); const took = (performance.now() - t0) / 1000; busy += took; now += took; shown.push({ at: now, text: out }); st.close();
  return { final: out, finishedAt: now, busy, shown };
}
window.run = async (set) => {
  const id = q.get('model'), dtype = JSON.parse(q.get('dtype')), lang = !/moonshine|\.en$/.test(id), streaming = id.startsWith('stream:');
  const t0 = performance.now();
  let pipe = null, tr = null;
  if (streaming) {   /* the model files are served from this origin, as the site would serve its own copy */
    const M = await import('./mw/index.js'), files = await (await fetch('model/files.json')).json();
    tr = await M.Transcriber.loadFromUrls(Object.fromEntries(files.map((f) => [f, 'model/' + f])), { modelArch: Number(id.split(':')[1]), options: JSON.parse(q.get('opts') || '{}') });
  }
  else pipe = await T.pipeline('automatic-speech-recognition', id, { dtype });
  const read = async (a) => String((await pipe(a, lang ? { language: 'en' } : {})).text || '').trim();
  const out = { model: id, dtype, threads: T.env.backends.onnx.wasm.numThreads, isolated: self.crossOriginIsolated, loadSecs: (performance.now() - t0) / 1000, passes: [], live: {} };
  const load = async (name) => new Float32Array(await (await fetch(name)).arrayBuffer());
  const long = await load('audio/' + set.streams[0].file); if (streaming) await liveStream(tr, long.subarray(0, 4 * RATE), 0.5); else await read(long.subarray(0, RATE));
  for (const L of streaming ? [] : [2, 4, 8, 16, 24]) { const ts = []; for (let r = 0; r < 3; r++) { const a = long.subarray(r * RATE, (r + L) * RATE), s = performance.now(); await read(a); ts.push((performance.now() - s) / 1000); } out.passes.push({ secs: L, took: +med(ts).toFixed(3) }); console.log('pass', L, med(ts).toFixed(2)); }
  for (const [name, cfg] of streaming ? [['stream-' + q.get('policy'), Number(q.get('policy'))]] : Object.entries(POLICIES).filter(([n]) => !q.get('policy') || q.get('policy').split(',').includes(n))) {
    let errs = 0, n = 0, lags = [], firsts = [], stops = [], busy = 0, secs = 0;
    for (const s of set.streams) {
      const a = await load('audio/' + s.file), r = streaming ? await liveStream(tr, a, cfg) : await live(read, a, cfg), ref = words(s.text);
      const al = align(ref, words(r.final)); errs += al.errors; n += ref.length; busy += r.busy; secs += a.length / RATE; stops.push(Math.max(0, r.finishedAt - a.length / RATE));
      /* when was each reference word spoken: spread evenly inside its utterance (LibriSpeech gives no word times) */
      const spoken = []; for (const u of s.utts) { const w = words(u.text); w.forEach((_, i) => spoken.push(u.start + (u.end - u.start) * (i + 1) / w.length)); }
      const seen = new Array(ref.length).fill(null); for (const sh of r.shown) { const h = align(ref, words(sh.text)).hit; h.forEach((x, i) => { if (x && seen[i] === null) seen[i] = sh.at; }); }
      seen.forEach((t, i) => { if (t !== null) lags.push(t - spoken[i]); });
      const f = r.shown.find((x) => x.text.trim()); if (f) firsts.push(f.at - s.utts[0].start);
    }
    lags.sort((x, y) => x - y);
    out.live[name] = { wer: +(100 * errs / n).toFixed(2), lagMedian: +med(lags).toFixed(2), lagP90: +lags[Math.floor(lags.length * 0.9)].toFixed(2), firstText: +med(firsts).toFixed(2), afterStop: +med(stops).toFixed(2), load: +(busy / secs).toFixed(2) };
    console.log(name, JSON.stringify(out.live[name]));
  }
  return out;
};
window.ready = true;
