import { chromium } from 'playwright';
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
const root = path.resolve('earshot/app');
fs.cpSync('stt/run/audio', path.join(root, 'audio'), { recursive: true });
fs.copyFileSync('stt/earshot.js', path.join(root, 'earshot-bench.js'));
fs.writeFileSync(path.join(root, 'earshot-bench.html'), '<!doctype html><meta charset="utf-8"><title>bench</title><script type="module" src="earshot-bench.js"></script>');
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
  args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows'],
});
const page = await ctx.newPage();
page.on('console', (m) => console.log(m.text().slice(0, 600)));
page.on('pageerror', (e) => console.log('page error', e.message.slice(0, 600)));
const q = new URLSearchParams({ model: process.env.MODEL || 'q4', device: process.env.DEVICE || '', where: process.env.WHERE || '' });
await page.goto('http://127.0.0.1:8790/earshot-bench.html?' + q);
await page.waitForFunction(() => window.ready, null, { timeout: 120000 });
console.log('adapter', JSON.stringify(await page.evaluate(() => window.adapter())));
const set = JSON.parse(fs.readFileSync('stt/run/audio/set.json', 'utf8'));
const out = await page.evaluate((s) => window.run(s), set);
fs.writeFileSync('result.json', JSON.stringify(out, null, 1));
await ctx.close();
server.close();
