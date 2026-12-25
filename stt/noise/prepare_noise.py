# Sound with nobody talking: three rooms from DEMAND (CC BY 4.0). Any word written for these is made up.
import io, json, os, time, urllib.request, zipfile
import numpy as np, soundfile
os.makedirs('stt/run/audio', exist_ok=True)
streams = []
for n, room in enumerate(['PCAFETER', 'OOFFICE', 'DKITCHEN', 'PSTATION']):
    req = urllib.request.Request('https://zenodo.org/api/records/1227121/files/%s_16k.zip/content' % room, headers={'User-Agent': 'research-fetch'})
    for k in range(5):
        try:
            with urllib.request.urlopen(req, timeout=600) as r: z = zipfile.ZipFile(io.BytesIO(r.read())); break
        except Exception:
            if k == 4: raise
            time.sleep(20)
    wav = next(x for x in z.namelist() if x.endswith('ch01.wav'))
    a, rate = soundfile.read(io.BytesIO(z.read(wav)), dtype='float32'); assert rate == 16000
    a = a[16000 * 30:16000 * 90].astype('float32')
    # as loud as speech would be at a normal level, so the question is "noise or words", not "is it audible"
    a.tofile('stt/run/audio/s%d.f32' % n)
    streams.append(dict(file='s%d.f32' % n, utts=[], text=''))
json.dump(dict(streams=streams), open('stt/run/audio/set.json', 'w'))
print('noise streams', len(streams))
