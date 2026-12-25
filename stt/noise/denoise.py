# Runs one noise canceller over every recording, in place, as it would sit between the microphone and the model.
# Speed is measured on one processor thread. Methods: none | rnnoise | gtcrn | dpdfnet | dpdfnet8 | deepfilternet3
import json, os, sys, time
import numpy as np
os.environ['OMP_NUM_THREADS'] = '1'
method, RATE = sys.argv[1], 16000
ADDED_DELAY_MS = dict(none=0, rnnoise=10, gtcrn=32, dpdfnet=20, dpdfnet8=20, deepfilternet3=40)   # from each model's own framing
def up48(x):
    from scipy.signal import resample_poly
    return resample_poly(x, 3, 1).astype('float32')
def down16(x):
    from scipy.signal import resample_poly
    return resample_poly(x, 1, 3).astype('float32')
size = 0
if method == 'gtcrn':
    import sherpa_onnx, urllib.request
    path = '/tmp/gtcrn_simple.onnx'
    if not os.path.exists(path):
        req = urllib.request.Request('https://huggingface.co/OpenVoiceOS-Model-Exports/gtcrn/resolve/main/gtcrn_simple.onnx', headers={'User-Agent': 'research-fetch'})
        open(path, 'wb').write(urllib.request.urlopen(req, timeout=300).read())
    size = os.path.getsize(path)
    d = sherpa_onnx.OfflineSpeechDenoiser(sherpa_onnx.OfflineSpeechDenoiserConfig(model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(gtcrn=sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(model=path), num_threads=1, provider='cpu')))
    def run(x):
        r = d.run(x, RATE); assert r.sample_rate == RATE; return np.asarray(r.samples, dtype='float32')
elif method.startswith('dpdfnet'):
    from dpdfnet import enhance, api
    name = 'baseline' if method == 'dpdfnet' else method
    enhance(np.zeros(RATE, dtype='float32'), RATE, model=name)   # fetch and load before timing
    for root, _, files in os.walk(os.path.expanduser('~/.cache')):
        for f in files:
            if f == name + '.onnx': size = os.path.getsize(os.path.join(root, f))
    def run(x): return np.asarray(enhance(x, RATE, model=name), dtype='float32')
elif method == 'deepfilternet3':
    import hashlib, urllib.request
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(1)
    from df.enhance import enhance, init_df
    # DeepFilterNet3 (MIT / Apache-2.0) weights from the Hugging Face copy, pinned by checksum
    base = '/tmp/dfn3'; os.makedirs(base + '/checkpoints', exist_ok=True)
    for name in ('config.ini', 'model.safetensors'):
        req = urllib.request.Request('https://huggingface.co/fal/DeepFilterNet3/resolve/main/' + name, headers={'User-Agent': 'research-fetch'})
        open(base + '/' + name, 'wb').write(urllib.request.urlopen(req, timeout=300).read())
    assert hashlib.sha256(open(base + '/model.safetensors', 'rb').read()).hexdigest() == '08edae645691c1af0e2401341444d26089c49f16cbdf8bbcfc511f8a2494cbe4', 'the weights are not the ones that were checked'
    sd = load_file(base + '/model.safetensors'); torch.save(sd, base + '/checkpoints/model_120.ckpt.best')
    model, state, _ = init_df(base, log_level='WARNING')
    assert all(torch.equal(v, sd[k]) for k, v in model.state_dict().items()), 'not every weight was loaded'
    size = sum(p.numel() for p in model.parameters()) * 4
    def run(x): return down16(enhance(model, state, torch.from_numpy(up48(x))[None]).squeeze(0).numpy())
elif method == 'rnnoise':
    from pyrnnoise import RNNoise
    import pyrnnoise
    for f in os.listdir(os.path.dirname(pyrnnoise.__file__)):
        if f.endswith(('.so', '.dylib', '.dll')): size = os.path.getsize(os.path.join(os.path.dirname(pyrnnoise.__file__), f))
    def run(x):
        d = RNNoise(sample_rate=48000)
        i16 = (np.clip(up48(x), -1, 1) * 32767).astype('int16')
        out = [f for _, f in d.denoise_chunk(i16[None], partial=True)]
        y = np.concatenate(out, axis=1)[0].astype('float32') / 32768.0
        return down16(y)
elif method != 'none':
    raise SystemExit('unknown method ' + method)
st = json.load(open('stt/run/audio/set.json'))
secs = spent = 0.0
for s in st['streams']:
    x = np.fromfile('stt/run/audio/' + s['file'], dtype='float32')
    secs += len(x) / RATE
    if method == 'none': continue
    t = time.perf_counter(); y = run(x); spent += time.perf_counter() - t
    assert abs(len(y) - len(x)) < RATE // 2 and np.isfinite(y).all(), (len(x), len(y))
    y = np.pad(y, (0, max(0, len(x) - len(y))))[:len(x)]
    np.clip(y, -1, 1).astype('float32').tofile('stt/run/audio/' + s['file'])
info = dict(method=method, msPerSecond=round(1000 * spent / secs, 1), addedDelayMs=ADDED_DELAY_MS[method], modelBytes=size)
json.dump(info, open('stt/run/audio/denoise.json', 'w'))
print('denoise', json.dumps(info))
