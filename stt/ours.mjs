/* serves the site's own speech files and runs stt/ours/bench.js in real Chrome */
import { chromium } from 'playwright';
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
const root = path.resolve('stt/ours');
fs.cpSync('stt/run/audio', path.join(root, 'audio'), { recursive: true });
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm', '.wav': 'audio/wav' };
const server = http.createServer((req, res) => {
  const file = path.join(root, decodeURIComponent(new URL(req.url, 'http://x').pathname));
  if (!file.startsWith(root + path.sep) || !fs.existsSync(file) || !fs.statSync(file).isFile()) { res.writeHead(404); return res.end(); }
  /* the same isolation as our live site: popups allowed, no cross-origin isolation */
  res.writeHead(200, { 'content-type': TYPES[path.extname(file)] || 'application/octet-stream', 'cross-origin-opener-policy': 'same-origin-allow-popups' });
  fs.createReadStream(file).pipe(res);
});
await new Promise((ok) => server.listen(8790, '127.0.0.1', ok));
const ctx = await chromium.launchPersistentContext(fs.mkdtempSync(path.join(os.tmpdir(), 'p-')), {
  channel: 'chrome', headless: process.env.HEADFUL !== '1',
  args: ['--enable-unsafe-webgpu', '--autoplay-policy=no-user-gesture-required', '--use-angle=metal', '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows'],
});
const page = await ctx.newPage();
page.on('console', (m) => console.log(m.text().slice(0, 600)));
page.on('pageerror', (e) => console.log('page error', e.message.slice(0, 600)));
await page.goto('http://127.0.0.1:8790/bench.html?model=' + encodeURIComponent(process.env.MODEL || 'nano'));
await page.waitForFunction(() => window.ready && window.run, null, { timeout: 120000 });
console.log('adapter', JSON.stringify(await page.evaluate(() => window.adapter())));
const set = JSON.parse(fs.readFileSync('stt/run/audio/set.json', 'utf8'));
const out = await page.evaluate((s) => window.run(s), set);
fs.writeFileSync('result.json', JSON.stringify(out, null, 1));
await ctx.close();
server.close();
