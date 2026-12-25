import { chromium } from 'playwright';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
const MODEL = process.env.MODEL || 'nano', MODES = (process.env.MODES || 'alone,cut,vad').split(',');
const root = path.resolve('noise-root'); fs.rmSync(root, { recursive: true, force: true });
fs.cpSync('earshot/app', root, { recursive: true });
fs.copyFileSync('stt/noise/page.js', path.join(root, 'page.js'));
fs.writeFileSync(path.join(root, 'index.html'), '<!doctype html><meta charset="utf-8"><title>noise</title><script src="gate.js"></script><script type="module" src="page.js"></script>');
{ const src = fs.readFileSync(path.join(root, 'js/live.js'), 'utf8'), was = 'const speech = e > Math.max(MIN_SPEECH_RMS, 3 * floor);';
  if (src.split(was).length !== 2) throw new Error('the loudness rule is not where it was');
  fs.writeFileSync(path.join(root, 'js/live_det.js'), src.replace(was, 'const speech = globalThis.vadGate(f);')); }
{ const f = path.join(root, 'js/asr.js'), was = 'tk.id(`<|${mode}|>`),', src = fs.readFileSync(f, 'utf8');   // one style name may be two of the model's tokens, such as clean+itn
  if (src.split(was).length !== 2) throw new Error('the prompt is not where it was');
  fs.writeFileSync(f, src.replace(was, "...mode.split('+').map((m) => tk.id(`<|${m}|>`)),")); }
fs.copyFileSync('stt/ours/speechgpu.js', path.join(root, 'gate.js'));
fs.mkdirSync(path.join(root, 'assets/vendor/ext/speechgate'), { recursive: true }); fs.copyFileSync('stt/ours/assets/vendor/ext/speechgate/speechgate.wasm', path.join(root, 'assets/vendor/ext/speechgate/speechgate.wasm'));
fs.cpSync('stt/run/audio', path.join(root, 'audio'), { recursive: true });
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm' };
const server = http.createServer((req, res) => {
  let p = decodeURIComponent(new URL(req.url, 'http://x').pathname); if (p === '/') p = '/index.html';
  const file = path.join(root, p);
  if (p === '/favicon.ico') { res.writeHead(204); return res.end(); }
  if (!file.startsWith(root + path.sep) || !fs.existsSync(file) || !fs.statSync(file).isFile()) { console.log('missing file', p); res.writeHead(404); return res.end(); }
  res.writeHead(200, { 'content-type': TYPES[path.extname(file)] || 'application/octet-stream', 'cross-origin-opener-policy': 'same-origin', 'cross-origin-embedder-policy': 'require-corp' }); fs.createReadStream(file).pipe(res);
});
await new Promise((ok) => server.listen(8791, '127.0.0.1', ok));
const set = JSON.parse(fs.readFileSync('stt/run/audio/set.json', 'utf8')), denoise = JSON.parse(fs.readFileSync('stt/run/audio/denoise.json', 'utf8'));
const words = (t) => String(t).toLowerCase().replace(/[^a-z0-9' ]+/g, ' ').split(/\s+/).filter(Boolean);
function score(ref, hyp) {   // word errors, split into wrong, missed and made-up words
  const n = ref.length, m = hyp.length, D = Array.from({ length: n + 1 }, (_, i) => { const r = new Int32Array(m + 1); r[0] = i; return r; }); for (let j = 0; j <= m; j++) D[0][j] = j;
  for (let i = 1; i <= n; i++) for (let j = 1; j <= m; j++) D[i][j] = Math.min(D[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1), D[i - 1][j] + 1, D[i][j - 1] + 1);
  let i = n, j = m, wrong = 0, missed = 0, madeUp = 0;
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && D[i][j] === D[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1)) { if (ref[i - 1] !== hyp[j - 1]) wrong++; i--; j--; }
    else if (i > 0 && D[i][j] === D[i - 1][j] + 1) { missed++; i--; }
    else { madeUp++; j--; }
  }
  return { wrong, missed, madeUp };
}
const browser = await chromium.launch({ channel: 'chrome', args: ['--disable-background-timer-throttling', '--disable-renderer-backgrounding'] });
const page = await browser.newPage(); page.setDefaultTimeout(0);
page.on('console', (m) => console.log(m.text().slice(0, 300))); page.on('pageerror', (e) => console.log('page error', e.message.slice(0, 600)));
const STYLE = process.env.STYLE || 'verbatim';
await page.goto('http://127.0.0.1:8791/?style=' + encodeURIComponent(STYLE)); await page.waitForFunction(() => window.ready, null, { timeout: 120000 });
const loaded = await page.evaluate((m) => window.load(m), MODEL); console.log('loaded', JSON.stringify(loaded));
const audioSecs = set.streams.reduce((t, s) => t + fs.statSync('stt/run/audio/' + s.file).size / 64000, 0);
const out = { style: STYLE, model: MODEL, speech: process.env.SPEECH || 'clean', cond: process.env.COND || '', denoise, audioSecs: +audioSecs.toFixed(1), loaded, modes: {} };
for (const mode of MODES) {
  const t = { errors: 0, wrong: 0, missed: 0, madeUp: 0, words: 0, written: 0, secs: 0, sentSecs: 0, streams: [] };
  for (const s of set.streams) {
    const r = mode === 'alone' ? await page.evaluate(([f, u]) => window.alone(f, u), [s.file, s.utts]) : await page.evaluate(([f, d]) => window.cut(f, d), [s.file, mode === 'vad']);
    const ref = words(s.text), hyp = words(r.text), sc = score(ref, hyp);
    t.wrong += sc.wrong; t.missed += sc.missed; t.madeUp += sc.madeUp; t.errors += sc.wrong + sc.missed + sc.madeUp; t.words += ref.length; t.written += hyp.length; t.secs += r.secs; t.sentSecs += r.sentSecs;
    t.streams.push({ file: s.file, text: r.text, ...sc });
    console.log(mode, s.file, 'errors', sc.wrong + sc.missed + sc.madeUp, '/', ref.length, 'written', hyp.length);
  }
  t.wer = t.words ? +(100 * t.errors / t.words).toFixed(2) : null; t.secs = +t.secs.toFixed(1); t.sentSecs = +t.sentSecs.toFixed(1);
  out.modes[mode] = t; fs.writeFileSync('result.json', JSON.stringify(out, null, 1));
  console.log('RESULT', mode, JSON.stringify({ wer: t.wer, wrong: t.wrong, missed: t.missed, madeUp: t.madeUp, written: t.written, words: t.words, secs: t.secs, sentSecs: t.sentSecs }));
}
await browser.close(); server.close();
