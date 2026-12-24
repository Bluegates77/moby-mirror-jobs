# LibriSpeech dev-clean (openslr.org/12, CC BY 4.0): six dictations of about 40 s, sentences joined with short pauses
import glob, json, os, random, subprocess, array
random.seed(7)
trans = {}
for f in glob.glob('LibriSpeech/dev-clean/*/*/*.trans.txt'):
    for line in open(f):
        k, t = line.strip().split(' ', 1); trans[k] = (os.path.join(os.path.dirname(f), k + '.flac'), t.lower())
def pcm(p):
    return subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-f', 'f32le', '-ac', '1', '-ar', '16000', '-'], capture_output=True, check=True).stdout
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
