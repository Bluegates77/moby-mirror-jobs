import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path'; import { chromium } from 'playwright';
const root = path.resolve('stt/run'), types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json' };
const srv = http.createServer((q, r) => { const p = path.join(root, decodeURIComponent(q.url.split('?')[0])); if (!p.startsWith(root) || !fs.existsSync(p)) { r.writeHead(404); return r.end(); }
  r.writeHead(200, { 'content-type': types[path.extname(p)] || 'application/octet-stream', 'cross-origin-opener-policy': 'same-origin', 'cross-origin-embedder-policy': 'require-corp', 'cross-origin-resource-policy': 'same-origin' }); fs.createReadStream(p).pipe(r); });
await new Promise((ok) => srv.listen(8765, ok));
const browser = process.env.PERSIST ? await chromium.launchPersistentContext('/tmp/profile', {}) : await chromium.launch(), page = await browser.newPage();   // a real profile has a real storage quota page.on('console', (m) => console.log('  page:', m.text().slice(0, 300))); page.on('pageerror', (e) => console.log('  error:', String(e).slice(0, 300)));
const u = new URLSearchParams({ model: process.env.MODEL, dtype: process.env.DTYPE, threads: process.env.THREADS, policy: process.env.POLICY || '', proxy: process.env.PROXY || '' });
await page.goto('http://localhost:8765/bench.html?' + u); await page.waitForFunction(() => window.ready);
const out = await page.evaluate((s) => window.run(s), JSON.parse(fs.readFileSync(path.join(root, 'audio/set.json'))));
fs.writeFileSync('result.json', JSON.stringify(out, null, 1)); console.log(JSON.stringify(out));
await browser.close(); srv.close();
