/* ==========================================================================
   SPEECH ON THE GRAPHICS CHIP, AND THE SPEECH DETECTOR (2026-12-24).
   Cohere Transcribe 2.0 runs on WebGPU with the engine in assets/vendor/ext/speechgpu-1 (rjwittams/earshot,
   Apache-2.0, our own copy), in a worker, from 4-bit model files that are smaller than the processor ones. A device
   with no usable graphics chip, or one whose chip fails to run it, keeps the processor path in modelrun.js.
   The model files are pinned here by address, size and SHA-256: a file that differs is thrown away. They come
   from the publisher's repository first and from our copy second, and are kept in the same browser cache as every
   other model, so "remove", "wipe" and the storage count need nothing new. Audio never leaves the device.
   The detector (assets/vendor/ext/speechgate, pykeio/earshot, MIT or Apache-2.0, 90 KB) says whether each 16 ms
   of sound is speech; live dictation uses it instead of a fixed loudness level.
   ========================================================================== */
const MR_GPU_DIR = 'assets/vendor/ext/speechgpu-1/';
const MR_GPU_FAIL = 'mr:gpufail';   /* this machine's chip could not run it (about this device only, so kept on it only) */
const MR_GPU_SPEC = {
  'CohereLabs__cohere-transcribe-2.0-nano': {
    repo: 'rjwittams/cohere-transcribe-2-nano-onnx-q4', rev: '9cc0018099d977756fb517f2f03c118a7661b661', mb: 259,
    files: {
      'encoder-fp16.onnx': [728663, '6cedf12c12bf5105f14f8ce2c8147cb3b3ea50bd3279c280c15daea279fe8a70'],
      'encoder-fp16.onnx.data': [213176832, 'cf98a431871280f6ebd481d92f6f43577186950a5318e548567c0dea9f36152b'],
      'encoder.onnx': [863923, '54c4b2730e5ab9d4aa07fe8fe5f2c12d6119be672cfe2fab8a3dab5e4caff162'],
      'encoder.onnx.data': [237529088, 'e16816f27c11cfb0eb1f18ea5b74cf679a46cbea73710607368637e0b7ef63ff'],
      'decoder.bin': [57731072, '909d47e667bac64b44c83d1887e96268ba014047ecc380a61a2c54d7bfd9af8e'],
      'decoder.json': [10956, '623bc25cd666b8bd020b1b03bbbe975e0f33a4114e2949b163dbd31993d9bc1c'],
    },
  },
  'CohereLabs__cohere-transcribe-2.0': {
    repo: 'rjwittams/cohere-transcribe-2-onnx-q4', rev: 'b9c7d3f8e0432961622014271c96cad6b58dce82', mb: 1192, big: true,
    files: {
      'encoder-fp16.onnx': [1592185, '31df512d70eb39bea18bed93c7a89ea801c15a19e80e3cd533abb0ba67c19273'],
      'encoder-fp16.onnx.data': [1154341376, '5ce8b417f97ebd42b3561730f018d0439e49085958cb28273245898ac4bdb6ac'],
      'encoder.onnx': [1880180, '236fc46345119c166ee66db253ae88001f5919b1f3bf49b745bc6d3e4ad4658f'],
      'encoder.onnx.data': [1282897920, 'a9b43e1515e0fa5e842f759ce490e03fe60d8c32354b9fb704cb406e60ea2290'],
      'decoder.bin': [94486528, '6ce634db92d23012f2939c3f0562dc20f9d53a7ccd0ae20e9b52fe3c379b74b3'],
      'decoder.json': [20996, '0ff9af4aeb859792cc7b9ffe54492cd5dc101da222f426505c526893928205e1'],
    },
  },
};

/* ---- can this device use its graphics chip? Asked once; null means no (a software stand-in counts as no) ---- */
let mrGpuAsked = null;
function mrGpu() {
  if (window.__mrGpu !== undefined) { MR.gpu = window.__mrGpu; return Promise.resolve(window.__mrGpu); }   /* the tests stand in for the chip */
  if (!mrGpuAsked) mrGpuAsked = (async () => {
    try {
      if (!navigator.gpu || !window.Worker || !window.caches || !window.crypto || !crypto.subtle || localStorage.getItem(MR_GPU_FAIL)) return null;
      const a = await navigator.gpu.requestAdapter();
      if (!a || a.isFallbackAdapter || (a.info && a.info.isFallbackAdapter)) return null;
      return { f16: a.features.has('shader-f16') };
    } catch { return null; }
  })().then((g) => { MR.gpu = g; return g; });
  return mrGpuAsked;
}
const mrPhone = () => /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent || '');
/* the chip to use for this model, or null: the large model is never put on a phone */
async function mrGpuFor(id) { const s = MR_GPU_SPEC[id]; return s && !(s.big && mrPhone()) ? mrGpu() : null; }
const mrGpuNames = (g) => { const e = g.f16 ? 'encoder-fp16.onnx' : 'encoder.onnx'; return [e, e + '.data', 'decoder.bin', 'decoder.json']; };
const mrGpuUrl = (s, f) => 'https://huggingface.co/' + s.repo + '/resolve/' + s.rev + '/' + f;
const mrGpuCopy = (s, f) => 'https://huggingface.co/datasets/Middle-child/moby-site-files/resolve/main/moby-models/speech-gpu/' + s.repo.replace('/', '__') + '/' + f;   /* our copy sits in the open dataset: the big one is gated and answers visitors 401 */
/* whether the files of the graphics version are all among these cache addresses */
function mrGpuIn(keys, id) {
  const s = MR_GPU_SPEC[id], has = (f) => keys.includes(mrGpuUrl(s, f));
  return has('decoder.bin') && has('decoder.json') && ['encoder-fp16.onnx', 'encoder.onnx'].some((e) => has(e) && has(e + '.data'));
}
async function mrGpuHave(id, g) {
  try { const c = await caches.open('transformers-cache'); for (const f of mrGpuNames(g)) if (!(await c.match(mrGpuUrl(MR_GPU_SPEC[id], f)))) return false; return true; } catch { return false; }
}
async function mrGpuForget(id) {
  const s = MR_GPU_SPEC[id]; if (!s) return; delete MR.fast[id];
  try { const c = await caches.open('transformers-cache'); for (const k of await c.keys()) if (k.url.includes('/' + s.repo + '/')) await c.delete(k); } catch { /* nothing kept */ }
}
/* the processor version of a model: whether it is kept, and removing only it */
const mrCpuUrl = (id, u) => { const m = MODEL_RUN[id]; return u.includes('/' + m.repo + '/') || u.includes('/' + id + '/') || !!(m.copy && u.includes('/' + m.copy + '/')); };
async function mrCpuKept(id) { try { const c = await caches.open('transformers-cache'); return (await c.keys()).some((k) => mrCpuUrl(id, k.url) && /\.onnx(\?|$)/.test(k.url)); } catch { return false; } }
async function mrCpuForget(id) { try { const c = await caches.open('transformers-cache'); for (const k of await c.keys()) if (mrCpuUrl(id, k.url)) await c.delete(k); } catch { /* nothing kept */ } }
/* the size to show for a model: of the version kept here, or else of the one a download would fetch */
function mrMb(id) {
  const m = MODEL_RUN[id], s = MR_GPU_SPEC[id];
  return s && (MR.fast[id] || (MR.gpu && !MR.slow[id] && !(s.big && mrPhone()))) ? s.mb : m.mb;
}

/* ---- download: one file, resumed from the byte it reached if the line breaks, checked before it is kept ---- */
async function mrGpuFetch(url, size, sha, tick, signal, gate) {
  const out = new Uint8Array(size); let got = 0, tries = 0;
  const hold = async () => { if (gate) { const w = gate.hold(); if (w) await w; } if (signal && signal.aborted) throw new DOMException('cancelled', 'AbortError'); };
  while (got < size) {
    await hold();
    try {
      const r = await fetch(url, { signal, headers: got ? { Range: 'bytes=' + got + '-' } : {} });
      if (got ? r.status !== 206 : !r.ok) throw Object.assign(new Error('the download answered ' + r.status), { final: true });
      const rd = r.body.getReader();
      for (;;) {
        await hold();
        const { done, value } = await rd.read(); if (done) break;
        if (got + value.length > size) throw Object.assign(new Error('the file is not the size it should be'), { final: true });
        out.set(value, got); got += value.length; tick(got);
      }
    } catch (e) { if (e.final || e.name === 'AbortError' || (signal && signal.aborted)) throw e; }
    if (got < size) { if (++tries > 4) throw new Error('the download kept breaking'); await new Promise((ok) => setTimeout(ok, 700 * tries)); }
  }
  const hex = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', out)), (b) => b.toString(16).padStart(2, '0')).join('');
  if (hex !== sha) throw new Error('the file did not check out');
  return out;
}
async function mrGpuGet(id, g, onProgress, signal, gate) {
  const s = MR_GPU_SPEC[id], c = await caches.open('transformers-cache'), names = mrGpuNames(g), total = names.reduce((a, f) => a + s.files[f][0], 0); let done = 0;
  try { await navigator.storage.persist(); } catch { /* the browser decides */ }
  for (const f of names) {
    const url = mrGpuUrl(s, f), size = s.files[f][0], sha = s.files[f][1], tick = (n) => { if (onProgress) onProgress(Math.min(0.99, (done + n) / total), f); };
    if (!(await c.match(url))) {
      let buf;
      try { buf = await mrGpuFetch(url, size, sha, tick, signal, gate); }
      catch (e) { if (signal && signal.aborted) throw e; buf = await mrGpuFetch(mrGpuCopy(s, f), size, sha, tick, signal, gate); }   /* the publisher failed: our copy, held to the same hash */
      await c.put(url, new Response(buf, { headers: { 'content-type': 'application/octet-stream', 'content-length': String(size) } }));
    }
    done += size; tick(0);
  }
}

/* ---- the worker that runs the model ---- */
function mrGpuLoad(id, g, signal) {
  const s = MR_GPU_SPEC[id], files = {}; mrGpuNames(g).forEach((f) => { files[f] = { size: s.files[f][0], sha256: s.files[f][1] }; });
  const w = new Worker(new URL(MR_GPU_DIR + 'worker.js', document.baseURI), { type: 'module' }), waiting = new Map(); let n = 0, dead = '';
  const end = (why) => { dead = why; w.terminate(); waiting.forEach((q) => q.no(new Error(why))); waiting.clear(); };
  const ask = (msg, move) => new Promise((ok, no) => { if (dead) { no(new Error(dead)); return; } const k = ++n; waiting.set(k, { ok, no }); w.postMessage({ ...msg, n: k }, move || []); });
  w.onmessage = ({ data }) => { const q = waiting.get(data.n); if (!q) return; waiting.delete(data.n); if (data.error) q.no(new Error(data.error)); else q.ok(data.value); };
  w.onerror = (e) => end('the graphics engine stopped: ' + ((e && e.message) || 'it did not start'));
  const pipe = { gpu: true, read: (audio, language, mode) => { const a = new Float32Array(audio); return ask({ op: 'read', audio: a, language, mode }, [a.buffer]); }, dispose: async () => end('closed') };   /* mode: 'clean' drops fillers for dictation; 'verbatim' is Cohere Transcribe's default */
  if (signal) signal.addEventListener('abort', () => end('closed'), { once: true });
  return ask({ op: 'load', dir: mrGpuUrl(s, ''), manifest: { files } }).then(() => pipe, async (e) => {
    end('closed');
    if (/network|not on this device|closed/i.test(e.message)) throw e;
    /* the chip could not run it: remember that, drop the files it cannot use, and let the processor version take over */
    try { localStorage.setItem(MR_GPU_FAIL, '1'); } catch { /* private window: asked again next visit */ }
    mrGpuAsked = null; MR.gpu = null; await mrGpuForget(id);
    throw Object.assign(new Error('this device’s graphics chip could not run it'), { gpu: true });
  });
}

/* ---- the speech detector: mrGate(module) gives a function (256 samples at 16 kHz) -> is this speech? ---- */
let mrGateAsked = null;
function mrGateModule() {
  if (window.__mrGate !== undefined) return Promise.resolve(window.__mrGate || null);   /* false: the tests (their "speech" is a tone) use the loudness rule */
  if (!mrGateAsked) mrGateAsked = fetch(new URL('assets/vendor/ext/speechgate/speechgate.wasm', document.baseURI))
    .then((r) => { if (!r.ok) throw new Error(String(r.status)); return r.arrayBuffer(); }).then((b) => WebAssembly.compile(b)).catch(() => { mrGateAsked = null; return null; });
  return mrGateAsked;
}
/* The detector hears a quiet microphone badly (at a hundredth of normal loudness it missed 26 of 150 recordings
   entirely), so what it is given is turned up first: towards the loudest recent sound, at most 100 times, and never
   so far that the room's own noise is lifted past a low level (a quiet room of people talking stays unheard). The
   loud sound is forgotten in about a second: remembered for longer, a quiet sentence after a loud one was missed
   (6 of 75 pairs). The noise is taken as the higher of the quietest tenth of the last 10 s and the quietest moment of
   the last quarter second, so a room that is heard again after speech is not turned up as if it were a voice (that was
   44% of such noise taken for speech). Digital silence (a muted or just opened microphone) is not the room, so it does
   not count. The model reads the untouched sound: it evens out loudness itself.
   In a quiet room the detector's own answer is taken. In a loud one (the speaker under 8 times the room's noise) it
   must be surer, and the sound must reach half the speaker's own level, so people further off do not keep a
   sentence open. These are the values measured best across quiet, quiet-microphone, office, cafeteria and hallway
   sound (STT_RESEARCH notes, "speech detectors"). */
function mrGate(mod) {
  const x = new WebAssembly.Instance(mod, {}).exports, every = [], sure = [], recent = [], lifted = new Float32Array(256); let held = 0, i = 0, floor = 0, level = null, peak = 0; x.reset();
  const pct = (a, p) => { const s = Float32Array.from(a).sort(), k = (s.length - 1) * p / 100, lo = Math.floor(k); return s[lo] + (s[Math.ceil(k)] - s[lo]) * (k - lo); };
  return (frame) => {
    let s2 = 0, top = 0; for (let j = 0; j < 256; j++) { s2 += frame[j] * frame[j]; top = Math.max(top, Math.abs(frame[j])); } const e = Math.sqrt(s2 / 256);
    peak = Math.max(top, peak * 0.99);   /* the loudest recent sound, halving in about 1 s */
    const noise = recent.length < 16 ? floor : Math.max(floor, Math.min(...recent)), gain = Math.max(1, Math.min(100, 0.3 / Math.max(peak, 1e-6), 0.004 / Math.max(noise, 1e-7)));
    for (let j = 0; j < 256; j++) lifted[j] = Math.max(-1, Math.min(1, frame[j] * gain));
    new Float32Array(x.memory.buffer, x.frame(), 256).set(lifted); const p = x.predict();
    held = Math.max(e, held * 0.92); if (e > 2e-5) { every.push(e); if (every.length > 625) every.shift(); recent.push(e); if (recent.length > 16) recent.shift(); }
    if (p >= 0.8) { sure.push(e); if (sure.length > 1250) sure.shift(); }
    if (i++ % 16 === 0) { floor = every.length ? pct(every, 10) : 0; level = sure.length > 30 ? pct(sure, 75) : null; }
    return level !== null && level < 8 * floor ? held >= 0.5 * level && p >= 0.75 : p >= 0.5;
  };
}
try { window.__mr.MR_GPU_SPEC = MR_GPU_SPEC; window.__mr.mrGpu = mrGpu; window.__mr.mrGpuFor = mrGpuFor; window.__mr.mrGate = mrGate; window.__mr.mrGateModule = mrGateModule; window.__mr.mrMb = mrMb; window.__mr.mrGpuFetch = mrGpuFetch; window.__mr.mrGpuGet = mrGpuGet; window.__mr.mrGpuHave = mrGpuHave; window.__mr.mrCpuKept = mrCpuKept; } catch { /* no window */ }
