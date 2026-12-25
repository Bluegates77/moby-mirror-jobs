import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path'; import { chromium } from 'playwright';
const root = path.resolve('stt/run'), types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json' };
const SITE = process.env.SITECSP ? (await fetch('https://middle-child.pages.dev/', { headers: { 'user-agent': 'research-fetch' } })).headers.get('content-security-policy') : '';
if (process.env.SITECSP && !SITE) throw new Error('could not read the site policy');
const srv = http.createServer((q, r) => { const p = path.join(root, decodeURIComponent(q.url.split('?')[0])); if (!p.startsWith(root) || !fs.existsSync(p)) { r.writeHead(404); return r.end(); }
  r.writeHead(200, { 'content-type': types[path.extname(p)] || 'application/octet-stream', ...(SITE ? { 'cross-origin-opener-policy': 'same-origin-allow-popups', 'content-security-policy': SITE } : { 'cross-origin-opener-policy': 'same-origin', 'cross-origin-embedder-policy': 'require-corp', 'cross-origin-resource-policy': 'same-origin' }) }); fs.createReadStream(p).pipe(r); });
if (process.env.MODEL.startsWith('stream:')) {   // fetch the model's files (MIT) from their publisher, once, into the served folder
  const M = (await import(path.join(root, 'mw/moonshine.mjs'))).default, mod = await M();
  const files = JSON.parse(mod.sttDependencies('en', process.env.MODEL.split(':')[1], false)).groups.flatMap((g) => g.files);
  fs.mkdirSync(path.join(root, 'model'), { recursive: true });
  for (const f of files) fs.writeFileSync(path.join(root, 'model', f.name), Buffer.from(await (await fetch(f.url)).arrayBuffer()));
  fs.writeFileSync(path.join(root, 'model/files.json'), JSON.stringify(files.map((f) => f.name)));
  console.log('model files', files.length, files.reduce((a, f) => a + f.size, 0));
}
await new Promise((ok) => srv.listen(8765, ok));
const browser = process.env.PERSIST ? await chromium.launchPersistentContext('/tmp/profile', {}) : await chromium.launch(), page = await browser.newPage();   // a real profile has a real storage quota
page.on('console', (m) => console.log('  page:', m.text().slice(0, 300))); page.on('pageerror', (e) => console.log('  error:', String(e).slice(0, 300)));
const u = new URLSearchParams({ model: process.env.MODEL, dtype: process.env.DTYPE, threads: process.env.THREADS, policy: process.env.POLICY || '', proxy: process.env.PROXY || '', opts: process.env.OPTS || '' });
if (+process.env.THROTTLE > 1) { await (await page.context().newCDPSession(page)).send('Emulation.setCPUThrottlingRate', { rate: +process.env.THROTTLE }); console.log('processor slowed', process.env.THROTTLE, 'times'); }   // a slower computer, roughly: the streaming engine reads on the page's own thread
await page.goto('http://localhost:8765/bench.html?' + u); console.log('isolated', await page.evaluate(() => self.crossOriginIsolated), 'site policy', !!SITE); await page.waitForFunction(() => window.ready);
const out = await page.evaluate((s) => window.run(s), JSON.parse(fs.readFileSync(path.join(root, 'audio/set.json'))));
fs.writeFileSync('result.json', JSON.stringify(out, null, 1)); console.log(JSON.stringify(out));
await browser.close(); srv.close();
