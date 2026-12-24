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
os.makedirs('stt/run/audio', exist_ok=True)
keys = sorted(trans); random.shuffle(keys); streams = []; k = 0
for n in range(int(os.environ.get('STREAMS', '6'))):
    buf = bytearray(4 * 8000); utts = []
    while len(buf) / 4 / 16000 < 36:
        p, t = trans[keys[k]]; k += 1; a = pcm(p)
        start = len(buf) / 4 / 16000; buf += a; utts.append(dict(start=start, end=len(buf) / 4 / 16000, text=t))
        buf += bytes(4 * int(16000 * random.choice([0.25, 0.5, 0.9])))
    open('stt/run/audio/s%d.f32' % n, 'wb').write(buf)
    streams.append(dict(file='s%d.f32' % n, utts=utts, text=' '.join(u['text'] for u in utts)))
json.dump(dict(streams=streams), open('stt/run/audio/set.json', 'w'))
print('streams', len(streams), 'seconds', round(sum(os.path.getsize('stt/run/audio/' + s['file']) / 64000 for s in streams)))
