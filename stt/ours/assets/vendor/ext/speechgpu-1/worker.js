/* Runs Cohere Transcribe on the graphics chip, off the page's thread so typing and animation stay smooth.
   The page downloads and checks the model files first (src/parts/modelrun.js); this only reads them back
   from the browser's cache. Messages: { n, op: 'load' | 'read', ... } -> { n, value } or { n, error }. */
import { Transcriber } from './asr.js';
import * as ort from './ort.js';

const here = new URL('./', import.meta.url).href;
let model = null, queue = Promise.resolve();

/* the graphics library's own code is over the host's 25 MB file limit, so it is stored in two pieces */
async function library() {
  const parts = await Promise.all([1, 2].map(async (i) => {
    const r = await fetch(here + 'ort-wasm-simd-threaded.asyncify.part' + i + '.wasm');
    if (!r.ok) throw new Error('network: part of the graphics library did not load (' + r.status + ')');
    return new Uint8Array(await r.arrayBuffer());
  }));
  const all = new Uint8Array(parts[0].length + parts[1].length);
  all.set(parts[0]); all.set(parts[1], parts[0].length);
  return all.buffer;
}

async function load({ dir, manifest }) {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = { mjs: here + 'ort-wasm-simd-threaded.asyncify.mjs' };
  ort.env.wasm.wasmBinary = await library();
  const t = await Transcriber.load({ base: here, dir, manifest, device: 'webgpu' });
  if (t.device !== 'webgpu') throw new Error('no graphics chip in this worker');
  /* the first reading compiles the shaders: do it now, on a second of faint noise, so the first words do not wait */
  const noise = new Float32Array(16000);
  for (let i = 0; i < noise.length; i++) noise[i] = (Math.random() - 0.5) * 0.004;
  await t.transcribeChunk(noise, { language: 'en' });
  model = t;
  return { encoder: t.encoderFile, decoder: t.decoderDevice };
}

async function read({ audio, language }) {
  if (!model) throw new Error('the model is not loaded');
  const segments = await model.transcribe(audio, { language: language || null, timestamps: false });
  return segments.map((s) => s.text).filter(Boolean).join(/^(zh|ja)$/.test(language || '') ? '' : ' ');
}

self.onmessage = ({ data }) => {
  queue = queue.then(async () => {
    try {
      const value = await (data.op === 'load' ? load(data) : data.op === 'read' ? read(data) : Promise.reject(new Error('unknown request')));
      self.postMessage({ n: data.n, value });
    } catch (e) {
      self.postMessage({ n: data.n, error: String((e && e.message) || e) });
    }
  });
};
