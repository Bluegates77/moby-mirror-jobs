/* Head to head: unchanged Earshot vs the site's live dictation, same recordings, same Mac, same two ways of feeding the sound.
   One browser per recording (a fake microphone file is a launch option). Scoring is the same code for both. */
import { chromium } from 'playwright';
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
const SYSTEM = process.env.SYSTEM, FEED = process.env.FEED, MODEL = process.env.MODEL || 'nano';
const VAD = SYSTEM === 'vad' || SYSTEM === 'vadraw';   /* the unchanged engine with its loudness rule swapped for the speech detector: 'vad' with the site's quiet-microphone wrapper round it, 'vadraw' the bare detector */
const root = path.resolve('h2h-root'); fs.rmSync(root, { recursive: true, force: true }); fs.mkdirSync(root);
if (SYSTEM === 'ours') { fs.cpSync('stt/ours', root, { recursive: true }); fs.copyFileSync('stt/h2h/ours.js', path.join(root, 'h2h.js')); fs.copyFileSync('stt/h2h/ours.html', path.join(root, 'index.html')); }
else { fs.cpSync('earshot/app', root, { recursive: true }); fs.copyFileSync('stt/h2h/theirs.js', path.join(root, 'h2h.js')); fs.writeFileSync(path.join(root, 'index.html'), '<!doctype html><meta charset="utf-8"><title>h2h theirs</title>' + (VAD ? '<script src="gate.js"></script>' : '') + '<script type="module" src="h2h.js"></script>'); }
if (VAD) {   /* one line of the built live session is swapped; everything else is as published */
  const f = path.join(root, 'js/live.js'), was = 'const speech = e > Math.max(MIN_SPEECH_RMS, 3 * floor);', src = fs.readFileSync(f, 'utf8');
  if (src.split(was).length !== 2) throw new Error('the loudness rule is not where it was');
  fs.writeFileSync(f, src.replace(was, 'const speech = globalThis.vadGate(f);'));
  fs.copyFileSync('stt/ours/speechgpu.js', path.join(root, 'gate.js'));
  fs.mkdirSync(path.join(root, 'assets/vendor/ext/speechgate'), { recursive: true }); fs.copyFileSync('stt/ours/assets/vendor/ext/speechgate/speechgate.wasm', path.join(root, 'assets/vendor/ext/speechgate/speechgate.wasm'));
}
fs.cpSync('stt/run/audio', path.join(root, 'audio'), { recursive: true });
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm', '.wav': 'audio/wav' };
const server = http.createServer((req, res) => {
  let p = decodeURIComponent(new URL(req.url, 'http://x').pathname); if (p === '/') p = '/index.html';
  const file = path.join(root, p);
  if (p === '/favicon.ico') { res.writeHead(204); return res.end(); }
  if (!file.startsWith(root + path.sep) || !fs.existsSync(file) || !fs.statSync(file).isFile()) { console.log('missing file', p); res.writeHead(404); return res.end(); }
  res.writeHead(200, { 'content-type': TYPES[path.extname(file)] || 'application/octet-stream', 'cross-origin-opener-policy': 'same-origin-allow-popups' }); fs.createReadStream(file).pipe(res);
});
await new Promise((ok) => server.listen(8790, '127.0.0.1', ok));
const wav = (f32) => { const a = new Float32Array(f32.buffer, f32.byteOffset, f32.length / 4), out = Buffer.alloc(44 + a.length * 2);
  out.write('RIFF', 0); out.writeUInt32LE(36 + a.length * 2, 4); out.write('WAVE', 8); out.write('fmt ', 12); out.writeUInt32LE(16, 16); out.writeUInt16LE(1, 20); out.writeUInt16LE(1, 22); out.writeUInt32LE(16000, 24); out.writeUInt32LE(32000, 28); out.writeUInt16LE(2, 32); out.writeUInt16LE(16, 34); out.write('data', 36); out.writeUInt32LE(a.length * 2, 40);
  for (let i = 0; i < a.length; i++) out.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(a[i] * 32767))), 44 + i * 2); return out; };
const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'h2h-'));
const set = JSON.parse(fs.readFileSync('stt/run/audio/set.json', 'utf8'));
const words = (t) => String(t).toLowerCase().replace(/[^a-z0-9' ]+/g, ' ').split(/\s+/).filter(Boolean);
function align(ref, hyp) { const n = ref.length, m = hyp.length, D = Array.from({ length: n + 1 }, (_, i) => { const r = new Int32Array(m + 1); r[0] = i; return r; }); for (let j = 0; j <= m; j++) D[0][j] = j;
  for (let i = 1; i <= n; i++) for (let j = 1; j <= m; j++) D[i][j] = Math.min(D[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1), D[i - 1][j] + 1, D[i][j - 1] + 1);
  const hit = new Array(n).fill(false); let i = n, j = m; while (i > 0 && j > 0) { if (D[i][j] === D[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1)) { if (ref[i - 1] === hyp[j - 1]) hit[i - 1] = true; i--; j--; } else if (D[i][j] === D[i - 1][j] + 1) i--; else j--; }
  return { errors: D[n][m], hit }; }
const med = (a) => a.slice().sort((x, y) => x - y)[a.length >> 1] || 0;
let errs = 0, n = 0; const lags = [], firsts = [], stops = [], streams = [];
for (const s of set.streams) {
  const f32 = fs.readFileSync('stt/run/audio/' + s.file), secs = f32.length / 4 / 16000;
  const args = ['--enable-unsafe-webgpu', '--autoplay-policy=no-user-gesture-required', '--use-angle=metal', '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows'];
  if (FEED === 'mic') { const w = path.join(os.tmpdir(), s.file + '.wav'); fs.writeFileSync(w, wav(f32)); args.push('--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream', '--use-file-for-fake-audio-capture=' + w + '%noloop'); }
  const ctx = await chromium.launchPersistentContext(profile, { channel: 'chrome', headless: false, args, permissions: ['microphone'] });
  const page = await ctx.newPage();
  /* PROC: which of the browser's three sound filters are switched off for this run (none = all three; ns, agc, ec = one). The engines are not edited. */
  if (process.env.PROC) await page.addInitScript((off) => { const real = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = (c) => real({ ...c, audio: { echoCancellation: !/none|ec/.test(off), noiseSuppression: !/none|ns/.test(off), autoGainControl: !/none|agc/.test(off) } }); }, process.env.PROC);
  page.on('console', (m) => console.log(m.text().slice(0, 300))); page.on('pageerror', (e) => console.log('page error', e.message.slice(0, 600)));
  await page.goto('http://127.0.0.1:8790/?feed=' + FEED + '&model=' + MODEL + '&vad=' + (VAD ? SYSTEM : ''));
  await page.waitForFunction(() => window.ready && window.load, null, { timeout: 120000 });
  await page.evaluate(() => window.load(), { timeout: 900000 });
  const r = await page.evaluate(([name, secs]) => window.one(name, secs), ['audio/' + s.file, secs]);
  await ctx.close();
  if (VAD && !(r.gate && r.gate.frames)) throw new Error('the detector was never asked');
  const ref = words(s.text), al = align(ref, words(r.final)); errs += al.errors; n += ref.length; stops.push(r.stop);
  const spoken = []; for (const u of s.utts) { const w = words(u.text); w.forEach((_, i) => spoken.push(u.start + (u.end - u.start) * (i + 1) / w.length)); }
  const seen = new Array(ref.length).fill(null); for (const sh of r.shown) align(ref, words(sh.text)).hit.forEach((x, i) => { if (x && seen[i] === null) seen[i] = sh.at; });
  seen.forEach((t, i) => { if (t !== null) lags.push(t - spoken[i]); });
  const f = r.shown.find((x) => x.text.trim()); if (f) firsts.push(f.at - s.utts[0].start);
  streams.push({ file: s.file, errors: al.errors, words: ref.length, final: r.final, heardSecs: r.heardSecs || null, gate: r.gate || null });
  console.log('stream', s.file, 'errors', al.errors, '/', ref.length);
}
lags.sort((x, y) => x - y);
const live = { system: SYSTEM, feed: FEED, model: MODEL, speech: process.env.SPEECH || 'clean', proc: process.env.PROC || 'all', cond: process.env.COND || '', wer: +(100 * errs / n).toFixed(2), errors: errs, words: n, lagMedian: +med(lags).toFixed(2), lagP90: +(lags[Math.floor(lags.length * 0.9)] || 0).toFixed(2), firstText: +med(firsts).toFixed(2), afterStop: +med(stops).toFixed(2), wordsSeen: lags.length };
console.log('RESULT', JSON.stringify(live));
fs.writeFileSync('result.json', JSON.stringify({ live, streams }, null, 1));
server.close();
