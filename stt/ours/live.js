/* copied unchanged from the site's modelrun.js (2026-12-25): live dictation */
const MRL = { RATE: 16000, MAX: 24, PAUSE: 0.6, VOICE: 0.012, STEP: 0.9, FAST: 0.3, LEAST: 0.25, BEFORE: 0.5 };   /* seconds; VOICE is the loudness rule used only when the speech detector is missing; STEP and FAST: new speech before the next reading (processor, graphics chip); LEAST: speech a stretch needs before it is read; BEFORE: sound kept ahead of the first speech */
const MRL_TAP = 'assets/mic-tap.v1.js';   /* the microphone tap on the audio thread */
async function mrWarm(id) {   /* load the model and run it once on a second of silence, so the first real reading is not the one that pays for compiling the graph (the first reading after a load is the slow one) */
  const p = await mrPipe(id); MR.warm = MR.warm || {}; if (!MR.warm[id]) MR.warm[id] = (async () => { try { await mrTranscribe(id, new Float32Array(16000)); } catch { /* a model that cannot warm up still reads */ } })(); await MR.warm[id]; return p;
}
function mrLive(stream, mid, onText, opt) {
  const C = window.AudioContext || window.webkitAudioContext; if (!C || !stream) return null; const o = Object.assign({ read: (a) => (window.__mrRead || mrTranscribe)(mid, a) }, opt || {});
  let ctx, src, mute, tap = null, sp = null, flushed = null; try { ctx = new C({ sampleRate: MRL.RATE }); src = ctx.createMediaStreamSource(stream); mute = ctx.createGain(); mute.gain.value = 0; mute.connect(ctx.destination); } catch { try { if (ctx) ctx.close(); } catch { /* closed */ } return null; }
  const rate = ctx.sampleRate || MRL.RATE, bufs = []; let n = 0, voiced = false, quiet = 0, parts = [], live = '', ranAt = 0, job = null, closed = false, ticks = 0, maxS = MRL.MAX, lastV = 0, firstV = -1;   /* lastV: the sample where the last speech ends; firstV: where the first begins (a reading starts a little before it and ends a little after lastV, so silence is never read) */
  let hits = [], spoke = 0, gate = null, waiting = rate === MRL.RATE, back = [], step = MRL.STEP;   /* hits: [end sample, length] of each piece of speech; back: sound that arrived before the detector did */
  const mark = (on, from, to) => { if (on) { if (!voiced) firstV = from; voiced = true; quiet = 0; lastV = to; hits.push([to, to - from]); spoke += to - from; } else quiet += (to - from) / rate; };
  const judge = (d, at) => { if (gate) { for (let i = 0; i + 256 <= d.length; i += 256) mark(gate(d.subarray(i, i + 256)), at + i, at + i + 256); return; } let s2 = 0; for (let i = 0; i < d.length; i++) s2 += d[i] * d[i]; mark(Math.sqrt(s2 / d.length) >= MRL.VOICE, at, at + d.length); };
  const ready = Promise.race([mrGateModule(), new Promise((q) => setTimeout(() => q(null), 3000))])   /* a detector that has not arrived in 3 s (a stalled connection) is not waited for: the loudness rule then, so words still show and Stop still answers */
    .then((mod) => { if (mod && waiting) gate = mrGate(mod); waiting = false; back.forEach((b) => judge(b[0], b[1])); back = []; });
  if (!(opt && opt.read) && !window.__mrRead) mrWarm(mid).then((p) => { if (p && p.gpu) step = MRL.FAST; }).catch(() => {});   /* the model loads (and, on a graphics chip, compiles) while the first words are spoken */
  const take = (d) => { if (closed) return; bufs.push(d); if (waiting) back.push([d, n]); else judge(d, n); n += d.length; };
  /* The sound is taken on the audio thread (assets/mic-tap.v1.js): while the page is busy the pieces wait their turn. The older tap runs on the page's own thread and drops sound whenever the page is busy (4 to 16% of it was lost on a Mac); it is only for a browser that cannot do the newer one, or when that file cannot be had. */
  const older = () => { if (closed) return; try { sp = ctx.createScriptProcessor(1024, 1, 1); sp.onaudioprocess = (e) => take(new Float32Array(e.inputBuffer.getChannelData(0))); src.connect(sp); sp.connect(mute); } catch { sp = null; } };
  const tapped = (async () => {
    try {
      let late = 0; await Promise.race([ctx.audioWorklet.addModule(new URL(MRL_TAP, document.baseURI).href), new Promise((_, no) => { late = setTimeout(() => no(new Error('slow')), 1500); })]).finally(() => clearTimeout(late));
      if (closed) return;
      tap = new AudioWorkletNode(ctx, 'mic-tap', { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1], channelCount: 1, channelCountMode: 'explicit' });
      let got = false; tap.port.onmessage = (e) => { got = true; if (e.data === 'done') { if (flushed) flushed(); } else take(e.data); };
      src.connect(tap); tap.connect(mute);
      /* a browser that accepts the tap but never sends anything (silence still arrives as zeros, so nothing at all means broken) gets the older one. Looked at twice, so sound that is only waiting for a busy page is not mistaken for none. */
      const silent = () => !closed && !got && ctx.state === 'running';
      setTimeout(() => { if (silent()) setTimeout(() => { if (!silent()) return; try { tap.port.onmessage = null; tap.port.postMessage('stop'); tap.disconnect(); } catch { /* gone */ } tap = null; older(); }, 200); }, 1000);
    } catch { older(); }
  })();
  if (ctx.state === 'suspended') ctx.resume().catch(() => {});
  const unplug = () => { try { if (sp) { sp.onaudioprocess = null; sp.disconnect(); } if (tap) { tap.port.onmessage = null; tap.port.postMessage('stop'); tap.disconnect(); } src.disconnect(); mute.disconnect(); } catch { /* disconnected */ } };
  const all = () => { const a = new Float32Array(n); let k = 0; for (const b of bufs) { a.set(b, k); k += b.length; } return a; }, tail = () => { const a = all(); return a.subarray(Math.max(0, firstV - Math.round(MRL.BEFORE * rate)), Math.min(a.length, lastV + Math.round(0.3 * rate))); }   /* only the stretch with voice in it is read: silence at either end costs reading time and invites made-up words */, secs = () => n / rate, said = () => { const w = []; for (const x of parts.concat(live ? [live] : [])) { const t = String(x).trim().split(/\s+/).filter(Boolean), key = (q) => String(q).toLowerCase().replace(/[^a-z0-9]/g, ''); while (t.length && w.length && key(t[0]) && key(t[0]) === key(w[w.length - 1])) t.shift(); w.push(...t); } return w.join(' '); };   /* a stretch cut in the middle of a word is read twice, once at the end of one stretch and once at the start of the next: the repeated first word is dropped */
  const commit = (upTo) => { if (live) parts.push(live); live = ''; const a = all(), cut = Math.min(upTo == null ? n : upTo, a.length), rest = a.slice(cut); bufs.length = 0; if (rest.length) bufs.push(rest); n = rest.length; lastV = Math.max(0, lastV - cut); firstV = lastV > 0 ? Math.max(0, firstV - cut) : -1; voiced = lastV > 0; if (voiced && firstV < 0) firstV = 0; quiet = (n - lastV) / rate; ranAt = 0; hits = hits.filter((h) => h[0] > cut).map((h) => [h[0] - cut, h[1]]); spoke = hits.reduce((t, h) => t + h[1], 0); };   /* what was heard while the reading ran stays for the next stretch (it used to be thrown away with the rest) */
  const pass = async (final) => {
    if (!voiced || spoke < MRL.LEAST * rate || secs() < 0.5) return; const len = n, t0 = performance.now(), text = await o.read(tail()), took = (performance.now() - t0) / 1000; try { if (window.__mrDbg) window.__mrDbg({ secs: +(len / rate).toFixed(1), took: +took.toFixed(1), final: !!final, text }); } catch { /* no hook */ } if (len / rate > 2 && !final) maxS = Math.max(4, Math.min(MRL.MAX, 2.5 / Math.max(0.05, took / (len / rate))));   /* a slow device (reading takes over 60% of the time it hears) cuts stretches at 10 s so each reading stays short */ live = String(text || '').trim(); ranAt = len; if (!final && !closed) onText(said());   /* a reading that finishes after Stop is still kept (it covers all the sound there is), so Stop does not read the same stretch a second time */
    if (!final && ((len / rate) > maxS || (quiet >= MRL.PAUSE && len / rate > 2 && lastV <= len + 4096))) commit(len);
  };
  const tick = () => { if (closed || job) return; ticks++; if (voiced && spoke >= MRL.LEAST * rate && ((lastV - ranAt) / rate >= step || (quiet >= 0.4 && lastV - ranAt >= 0.25 * rate))) job = pass(false)   /* a pause is the moment to read what was said since the last reading, so Stop has nothing left to read */.catch(() => {}).then(() => { job = null; }); else if (live && quiet >= MRL.PAUSE && secs() > 2 && ranAt >= lastV - 4096) { commit(); onText(said()); } };
  const timer = setInterval(tick, 150);
  return {
    text: said,
    async stop() {
      clearInterval(timer); await tapped;
      if (tap && !closed) await new Promise((ok) => { flushed = ok; setTimeout(ok, 300); try { tap.port.postMessage('flush'); } catch { ok(); } });   /* the last few hundredths of a second are still in the tap */
      closed = true; unplug();
      try { await ready; } catch { /* the loudness rule was used */ }
      try { if (job) await job; } catch { /* its pass failed: the final reading below decides */ }
      let err = null; try { if (voiced && spoke >= MRL.LEAST * rate && (!ranAt || lastV - ranAt >= 0.25 * rate)) await pass(true); } catch (e) { err = e; }   /* only when there is new sound the last reading has not heard (about a second or more) */
      const out = said(); try { ctx.close(); } catch { /* closed */ } bufs.length = 0; n = 0; if (err && !out) throw err; return out;
    },
    abort() { closed = true; clearInterval(timer); unplug(); try { ctx.close(); } catch { /* closed */ } bufs.length = 0; n = 0; back = []; },
  };
}
