# LibriSpeech dev-clean (openslr/librispeech_asr on Hugging Face, CC BY 4.0): six dictations of about 40 s, sentences joined with short pauses
import io, json, os, random
import soundfile
random.seed(7)
import pyarrow.parquet as pq
MED = os.environ.get('SPEECH') == 'medical'   # ekacare/eka-medical-asr-evaluation-dataset (MIT): doctors, Indian English, drug names
trans = {}
for i, r in enumerate(pq.read_table('dev.parquet').to_pylist()):
    a = r['audio']; data = a if isinstance(a, bytes) else a['bytes']
    trans[r.get('id') or r.get('md5_audio') or str(i)] = (data, r['text'].lower())
def pcm(data):   # LibriSpeech is already 16 kHz mono
    a, rate = soundfile.read(io.BytesIO(data), dtype='float32'); a = a if a.ndim == 1 else a.mean(axis=1); assert rate == 16000
    return a.tobytes()
COND = os.environ.get('COND') or ''   # '' clean | quiet (40 dB down) | office10 | cafe5 (room noise from DEMAND, CC BY 4.0, at that signal-to-noise ratio)
ROOMS = dict(office='OOFFICE', cafe='PCAFETER')
def rooms(name):
    import urllib.request, zipfile
    req = urllib.request.Request('https://zenodo.org/api/records/1227121/files/%s_16k.zip/content' % ROOMS[name], headers={'User-Agent': 'research-fetch'})
    for n in range(5):
        try:
            with urllib.request.urlopen(req, timeout=600) as r: z = zipfile.ZipFile(io.BytesIO(r.read())); break
        except Exception:
            if n == 4: raise
            import time; time.sleep(20)
    wav = next(x for x in z.namelist() if x.endswith('ch01.wav'))
    a, rate = soundfile.read(io.BytesIO(z.read(wav)), dtype='float32'); assert rate == 16000
    return a
def condition(buf):
    import numpy as np
    x = np.frombuffer(bytes(buf), dtype='float32').copy()
    if COND.startswith('office') or COND.startswith('cafe'):
        room = 'office' if COND.startswith('office') else 'cafe'; snr = float(COND[len(room):])
        noise = rooms(room); noise = np.tile(noise, len(x) // len(noise) + 1)[:len(x)]
        speech = np.sqrt(np.mean(x[np.abs(x) > 0.01] ** 2))
        x = x + noise * (speech / (np.sqrt(np.mean(noise ** 2)) + 1e-12) * 10 ** (-snr / 20))
    if COND == 'quiet': x = x * 0.01
    return np.clip(x, -1, 1).astype('float32').tobytes()
os.makedirs('stt/run/audio', exist_ok=True)
keys = sorted(trans); random.shuffle(keys); streams = []; k = int(os.environ.get('SKIP') or 0)   # SKIP: leave out the first clips, for a set nothing was tuned on
for n in range(int(os.environ.get('STREAMS', '6'))):
    buf = bytearray(4 * 8000); utts = []
    while len(buf) / 4 / 16000 < 36:
        p, t = trans[keys[k]]; k += 1; a = pcm(p)
        start = len(buf) / 4 / 16000; buf += a; utts.append(dict(start=start, end=len(buf) / 4 / 16000, text=t))
        buf += bytes(4 * int(16000 * random.choice([0.25, 0.5, 0.9])))
    open('stt/run/audio/s%d.f32' % n, 'wb').write(condition(buf) if COND else buf)
    streams.append(dict(file='s%d.f32' % n, utts=utts, text=' '.join(u['text'] for u in utts)))
json.dump(dict(streams=streams), open('stt/run/audio/set.json', 'w'))
print('streams', len(streams), 'seconds', round(sum(os.path.getsize('stt/run/audio/' + s['file']) / 64000 for s in streams)))
