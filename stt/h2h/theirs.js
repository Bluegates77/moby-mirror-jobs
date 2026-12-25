/* Earshot unchanged (rjwittams/earshot, its own LiveSession), one recording per page load.
   feed=direct: raw 16 kHz samples at speaking speed into the session; feed=mic: its own microphone path (start()). */
import { openModels, Speech } from './js/engine.js';
import { LiveSession } from './js/live.js';
const RATE = 16000, HUB = { nano: 'https://huggingface.co/rjwittams/cohere-transcribe-2-nano-onnx-q4/resolve/main/', large: 'https://huggingface.co/rjwittams/cohere-transcribe-2-onnx-q4/resolve/main/' };
const q = new URLSearchParams(location.search);
let asr = null;
window.load = async () => {
  const model = q.get('model') === 'large' ? 'large-q4' : 'q4', m = await openModels(null);
  asr = await Speech.load(m, { model, dir: HUB[q.get('model') === 'large' ? 'large' : 'nano'], device: 'auto' });
  await asr.transcribeChunk(new Float32Array(3 * RATE), { language: 'en' });
  return asr.info;
};
window.one = async (name, secs) => {
  const shown = []; let start = 0;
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
  return { shown, final, stop, heardSecs: r.audio.length / RATE };
};
window.ready = true;
