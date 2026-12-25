/* The site's own live dictation (mrLive + its detector + the graphics worker), one recording per page load.
   feed=direct: raw 16 kHz samples at speaking speed in place of the browser's capture; feed=mic: getUserMedia, as the site does. */
const RATE = 16000, q = new URLSearchParams(location.search);
const id = q.get('model') === 'large' ? 'CohereLabs__cohere-transcribe-2.0' : 'CohereLabs__cohere-transcribe-2.0-nano';
window.load = async () => {
  const g = await mrGpu(); if (!g) throw new Error('no graphics chip');
  await mrGpuGet(id, g); PIPE = await mrGpuLoad(id, g); await PIPE.read(new Float32Array(3 * RATE), 'en', 'clean'); await mrGateModule();
  return { chip: g };
};
window.one = async (name, secs) => {
  const shown = []; let start = 0, port = null, stream = null, heard = 0;
  const on = (text) => { if (start) shown.push({ at: (performance.now() - start) / 1000, text }); };
  if (q.get('feed') === 'mic') {
    start = performance.now(); stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
    const live = mrLive(stream, id, on);
    await new Promise((ok) => setTimeout(ok, secs * 1000 + 800 - (performance.now() - start)));
    const s0 = performance.now(), final = await live.stop(), stop = (performance.now() - s0) / 1000; shown.push({ at: (performance.now() - start) / 1000, text: final }); stream.getTracks().forEach((t) => t.stop());
    return { shown, final, stop };
  }
  const a = new Float32Array(await (await fetch(name)).arrayBuffer());
  const AC = window.AudioContext, AW = window.AudioWorkletNode;
  window.AudioContext = class { constructor() { this.sampleRate = RATE; this.state = 'running'; this.destination = {}; this.audioWorklet = { addModule: async () => {} }; } createMediaStreamSource() { return { connect() {}, disconnect() {} }; } createGain() { return { gain: { value: 0 }, connect() {}, disconnect() {} }; } resume() { return Promise.resolve(); } close() { return Promise.resolve(); } };
  window.AudioWorkletNode = class { constructor() { this.port = { onmessage: null, postMessage: (m) => { if (m === 'flush') setTimeout(() => this.port.onmessage && this.port.onmessage({ data: 'done' }), 0); } }; port = this.port; } connect() {} disconnect() {} };
  const live = mrLive({}, id, on);
  while (!(port && port.onmessage)) await new Promise((ok) => setTimeout(ok, 5));
  let fed = 0; start = performance.now();
  await new Promise((done) => { const t = setInterval(() => { const due = Math.min(a.length, Math.floor((performance.now() - start) / 1000 * RATE)); while (due - fed >= 1024 || (due === a.length && fed < a.length)) { const n = Math.min(1024, due - fed); port.onmessage({ data: a.slice(fed, fed + n) }); fed += n; } if (fed >= a.length) { clearInterval(t); done(); } }, 20); });
  window.AudioContext = AC; window.AudioWorkletNode = AW;
  const s0 = performance.now(), final = await live.stop(), stop = (performance.now() - s0) / 1000; shown.push({ at: (performance.now() - start) / 1000, text: final });
  return { shown, final, stop };
};
window.ready = true;
