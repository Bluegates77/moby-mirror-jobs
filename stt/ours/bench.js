/* The site's own live dictation (speech detector, pacing, graphics-chip worker), fed recordings at real speaking speed
   through a media stream, as a microphone would be. Same measures as earshot.js. */
const RATE = 16000, q = new URLSearchParams(location.search), sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
const med = (a) => a.slice().sort((x, y) => x - y)[a.length >> 1] || 0;
const words = (t) => String(t).toLowerCase().replace(/[^a-z0-9' ]+/g, ' ').split(/\s+/).filter(Boolean);
function align(ref, hyp) {
  const n = ref.length, m = hyp.length, D = Array.from({ length: n + 1 }, (_, i) => { const r = new Int32Array(m + 1); r[0] = i; return r; });
  for (let j = 0; j <= m; j++) D[0][j] = j;
  for (let i = 1; i <= n; i++) for (let j = 1; j <= m; j++) D[i][j] = Math.min(D[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1), D[i - 1][j] + 1, D[i][j - 1] + 1);
  const hit = new Array(n).fill(false); let i = n, j = m;
  while (i > 0 && j > 0) { if (D[i][j] === D[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1)) { if (ref[i - 1] === hyp[j - 1]) hit[i - 1] = true; i--; j--; } else if (D[i][j] === D[i - 1][j] + 1) i--; else j--; }
  return { errors: D[n][m], hit };
}
/* how much of the sound reaches the page: a second listener beside the site's own, counting samples and energy */
const HEARD = { n: 0, e: 0, gap: 0, at: 0 }, sp0 = AudioContext.prototype.createScriptProcessor;
AudioContext.prototype.createScriptProcessor = function (...a) { const node = sp0.apply(this, a); node.addEventListener('audioprocess', (ev) => { const d = ev.inputBuffer.getChannelData(0); for (let i = 0; i < d.length; i++) HEARD.e += d[i] * d[i]; HEARD.n += d.length; if (HEARD.at) HEARD.gap += Math.max(0, ev.playbackTime - HEARD.at); HEARD.at = ev.playbackTime + ev.inputBuffer.duration; }); return node; };
/* the same source, tapped on the audio thread (an AudioWorklet) instead: does that lose less? */
const TAP = URL.createObjectURL(new Blob(["registerProcessor('tap', class extends AudioWorkletProcessor { constructor() { super(); this.n = 0; this.e = 0; this.port.onmessage = () => this.port.postMessage([this.n, this.e]); } process(i) { const d = i[0] && i[0][0]; if (d) { this.n += d.length; for (let k = 0; k < d.length; k++) this.e += d[k] * d[k]; } return true; } });"], { type: 'text/javascript' }));
let TAPPED = null; const ms0 = AudioContext.prototype.createMediaStreamSource;
AudioContext.prototype.createMediaStreamSource = function (stream) { const src = ms0.call(this, stream), ctx = this; TAPPED = ctx.audioWorklet.addModule(TAP).then(() => { const w = new AudioWorkletNode(ctx, 'tap'), g = ctx.createGain(); g.gain.value = 0; src.connect(w); w.connect(g); g.connect(ctx.destination); return w; }); return src; };
const tapped = async () => { const w = await TAPPED; return new Promise((ok) => { w.port.onmessage = (ev) => ok(ev.data); w.port.postMessage(0); }); };
window.adapter = async () => { const a = await navigator.gpu?.requestAdapter(); return a ? { vendor: a.info?.vendor, f16: a.features.has('shader-f16'), fallback: !!a.info?.isFallbackAdapter } : null; };
window.run = async (set) => {
  const id = q.get('model') === 'large' ? 'CohereLabs__cohere-transcribe-2.0' : 'CohereLabs__cohere-transcribe-2.0-nano';
  const g = await mrGpu(); if (!g) throw new Error('no graphics chip');
  let t0 = performance.now(); await mrGpuGet(id, g); const got = (performance.now() - t0) / 1000;
  t0 = performance.now(); PIPE = await mrGpuLoad(id, g);
  const out = { model: id, chip: await window.adapter(), downloadSecs: +got.toFixed(1), loadSecs: +((performance.now() - t0) / 1000).toFixed(1), detector: !!(await mrGateModule()), streams: [] };
  let errs = 0, n = 0, lags = [], firsts = [], stops = [], reads = [];
  for (const s of set.streams) {
    const a = new Float32Array(await (await fetch('audio/' + s.file)).arrayBuffer());
    const ctx = new AudioContext({ sampleRate: RATE }), dest = ctx.createMediaStreamDestination(), buf = ctx.createBuffer(1, a.length, RATE); buf.copyToChannel(a, 0);
    const shown = []; let start = 0;
    const mine = [], from = (window.__lens || []).length; window.__mrDbg = (d) => { reads.push(d); mine.push(d); }; HEARD.n = 0; HEARD.e = 0; HEARD.gap = 0; HEARD.at = 0; let energy = 0; for (let i = 0; i < a.length; i++) energy += a[i] * a[i];
    const live = mrLive(dest.stream, id, (text) => { if (start) shown.push({ at: (performance.now() - start) / 1000, text }); });
    await sleep(500);
    const src = ctx.createBufferSource(); src.buffer = buf; src.connect(dest); const ended = new Promise((ok) => { src.onended = ok; });
    start = performance.now(); src.start(); await ended;
    const [wn, we] = await tapped(), stopped = performance.now(), final = await live.stop(); stops.push((performance.now() - stopped) / 1000); shown.push({ at: (performance.now() - start) / 1000, text: final }); await ctx.close();
    const ref = words(s.text), al = align(ref, words(final)); errs += al.errors; n += ref.length;
    const spoken = []; for (const u of s.utts) { const w = words(u.text); w.forEach((_, i) => spoken.push(u.start + (u.end - u.start) * (i + 1) / w.length)); }
    const seen = new Array(ref.length).fill(null); for (const sh of shown) align(ref, words(sh.text)).hit.forEach((x, i) => { if (x && seen[i] === null) seen[i] = sh.at; });
    seen.forEach((t, i) => { if (t !== null) lags.push(t - spoken[i]); });
    const f = shown.find((x) => x.text.trim()); if (f) firsts.push(f.at - s.utts[0].start);
    out.streams.push({ final, updates: shown.length, heardEnergyPct: +(100 * HEARD.e / energy).toFixed(2), heardSecs: +(HEARD.n / RATE).toFixed(1), secs: +(a.length / RATE).toFixed(1), gapSecs: +HEARD.gap.toFixed(2), worklet: { secs: +(wn / RATE).toFixed(1), energyPct: +(100 * we / energy).toFixed(2) }, dbg: mine, lens: (window.__lens || []).slice(from) });
    const o = out.streams[out.streams.length - 1]; console.log('stream', s.file, 'errors', al.errors, '/', ref.length, 'scriptProcessor', o.heardSecs + 's', o.heardEnergyPct + '%', 'gaps', o.gapSecs + 's', '| worklet', o.worklet.secs + 's', o.worklet.energyPct + '%', '| file', o.secs + 's');
  }
  lags.sort((x, y) => x - y);
  out.live = { wer: +(100 * errs / n).toFixed(2), lagMedian: +med(lags).toFixed(2), lagP90: +(lags[Math.floor(lags.length * 0.9)] || 0).toFixed(2), firstText: +med(firsts).toFixed(2), afterStop: +med(stops).toFixed(2), wordsSeen: lags.length, words: n, readMedianSecs: med(reads.map((r) => r.took)), reads: reads.length };
  console.log('RESULT', JSON.stringify(out.live));
  return out;
};
window.ready = true;
