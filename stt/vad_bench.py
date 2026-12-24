"""Which speech detector should decide what the transcriber hears?

  python stt/vad_bench.py prepare            builds vadset/: ~10 minutes of speech with pauses, true speech marks and noise
  python stt/vad_bench.py run <detector> <condition>     writes result.json

The speech is LibriSpeech dev-clean (CC BY 4.0), the room noise DEMAND (CC BY 4.0, zenodo 1227121).
"True speech" is marked from the CLEAN recording, before noise or level changes are added.
The segment rules copy the engine's live mode: keep 0.5 s before the onset, end after 1 s of silence, split at 20 s,
and drop anything with less than 0.25 s of speech.
"""
import io, json, os, sys, time, urllib.request, zipfile
import numpy as np
import soundfile as sf

SR = 16000
ROOMS = {'office': 'OOFFICE', 'cafeteria': 'PCAFETER', 'hallway': 'OHALLWAY'}
CONDITIONS = {'clean': (None, None, 0), 'quiet-mic': (None, None, -30), 'office-10': ('office', 10, 0),
              'cafeteria-5': ('cafeteria', 5, 0), 'hallway-10': ('hallway', 10, 0),
              'cafeteria-15': ('cafeteria', 15, 0), 'office-5': ('office', 5, 0)}


def fetch(url, path):
    req = urllib.request.Request(url, headers={'User-Agent': 'research-fetch'})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=600) as r, open(path, 'wb') as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            return
        except Exception:
            if attempt == 4:
                raise
            time.sleep(15 * (attempt + 1))


def marks(x):
    """True speech per 10 ms of a clean utterance: within 35 dB of its loud parts, gaps under 0.2 s filled."""
    n = len(x) // 160
    e = np.sqrt(np.mean(x[:n * 160].reshape(n, 160) ** 2, axis=1) + 1e-12)
    on = e > np.percentile(e, 95) * 10 ** (-35 / 20)
    idx = np.flatnonzero(on)
    for a, b in zip(idx, idx[1:]):
        if 1 < b - a <= 20:
            on[a:b] = True
    return on


def prepare():
    import pyarrow.parquet as pq
    os.makedirs('vadset', exist_ok=True)
    fetch('https://huggingface.co/datasets/openslr/librispeech_asr/resolve/main/clean/validation/0000.parquet', 'vadset/dev.parquet')
    rows = pq.read_table('vadset/dev.parquet', columns=['audio']).column('audio').to_pylist()
    rng = np.random.default_rng(7)
    order, k = rng.permutation(len(rows)), 0
    speech, truth = [], []
    total = 0
    while total < 600 * SR:
        x, sr = sf.read(io.BytesIO(rows[order[k]]['bytes']), dtype='float32'); k += 1
        assert sr == SR
        x = x[:len(x) // 160 * 160]
        gap = np.zeros(int(rng.uniform(0.6, 5.0) * 100) * 160, dtype='float32')
        speech += [gap, x]; truth += [np.zeros(len(gap) // 160, bool), marks(x)]
        total += len(gap) + len(x)
    np.save('vadset/speech.npy', np.concatenate(speech)); np.save('vadset/truth.npy', np.concatenate(truth))
    for room, code in ROOMS.items():
        fetch(f'https://zenodo.org/api/records/1227121/files/{code}_16k.zip/content', 'vadset/n.zip')
        with zipfile.ZipFile('vadset/n.zip') as z:
            name = next(n for n in z.namelist() if n.endswith('ch01.wav'))
            noise, sr = sf.read(io.BytesIO(z.read(name)), dtype='float32'); assert sr == SR
        np.save(f'vadset/{room}.npy', noise)
    os.remove('vadset/dev.parquet'); os.remove('vadset/n.zip')


def audio_for(condition):
    room, snr, gain = CONDITIONS[condition]
    x, truth = np.load('vadset/speech.npy'), np.load('vadset/truth.npy')
    if room:
        noise = np.load(f'vadset/{room}.npy')
        noise = np.tile(noise, len(x) // len(noise) + 1)[:len(x)]
        level = np.sqrt(np.mean(x[np.repeat(truth, 160)] ** 2))
        x = x + noise * (level / (np.sqrt(np.mean(noise ** 2)) + 1e-12) * 10 ** (-snr / 20))
    x = np.clip(x * 10 ** (gain / 20), -1, 1).astype('float32')
    return x, truth


# ---- detectors: each gives (frame length in samples, list of per-frame scores) ----
def loudness(x):
    """The engine's own rule (src/live.ts): louder than 3x the 10th-percentile noise floor, never below 0.002."""
    frame, hist, out = 480, [], []
    for i in range(0, len(x) - frame + 1, frame):
        e = float(np.sqrt(np.mean(x[i:i + frame] ** 2)))
        hist.append(e)
        if len(hist) > 333:
            hist.pop(0)
        floor = sorted(hist)[int(len(hist) * 0.1)]
        out.append(1.0 if e > max(0.002, 3 * floor) else 0.0)
    return frame, out


def earshot_det(x):
    import earshot
    d = earshot.Detector()
    pcm = (x * 32767).astype(np.int16)
    return 256, [float(d.predict_i16(pcm[i:i + 256])) for i in range(0, len(pcm) - 255, 256)]


def silero(x):
    import torch
    from silero_vad import load_silero_vad
    torch.set_num_threads(1)
    m = load_silero_vad(onnx=True)
    return 512, [float(m(torch.from_numpy(x[i:i + 512]), SR).item()) for i in range(0, len(x) - 511, 512)]


def webrtc(x):
    import webrtcvad
    v = webrtcvad.Vad(2)
    pcm = (x * 32767).astype(np.int16).tobytes()
    return 480, [1.0 if v.is_speech(pcm[i:i + 960], SR) else 0.0 for i in range(0, len(pcm) - 959, 960)]


def ours(x, probs, noisy_th, near):
    """Earshot, made stricter only when the room is loud.
    level = how loud the speaker is (from frames Earshot is sure about, last 20 s), floor = the quietest tenth.
    Quiet room: Earshot at 0.5. Loud room (voice under 4x the floor): Earshot must be surer, and the sound must
    reach `near` of the speaker's own level, so people talking further away do not keep a sentence open."""
    frame, held, out = 256, 0.0, []
    every, sure = [], []
    for i, p in enumerate(probs):
        e = float(np.sqrt(np.mean(x[i * frame:(i + 1) * frame] ** 2)))
        held = max(e, held * 0.92)            # about 200 ms, so soft consonants stay with their word
        every.append(e); every = every[-625:]
        if p >= 0.8:
            sure.append(e); sure = sure[-1250:]
        if i % 16 == 0:                        # re-estimate four times a second
            floor = float(np.percentile(every, 10))
            level = float(np.percentile(sure, 75)) if len(sure) > 30 else None
        noisy = level is not None and level < 4 * floor * 2
        out.append(float(held >= near * level and p >= noisy_th) if noisy else float(p >= 0.5))
    return out


def site(x):
    """What the site does today (src/parts/modelrun.js): 4096-sample blocks, voice if RMS >= 0.012."""
    return 4096, [1.0 if np.sqrt(np.mean(x[i:i + 4096] ** 2)) >= 0.012 else 0.0 for i in range(0, len(x) - 4095, 4096)]


def site_segments(frame, scores):
    """Its stretches: everything since the last cut is kept; cut after 0.6 s of quiet; a stretch with no voice is never read."""
    out, start, voiced, quiet = [], 0, False, 0.0
    for i, s in enumerate(scores):
        end = (i + 1) * frame
        if s:
            voiced, quiet = True, 0.0
        else:
            quiet += frame / SR
        if (voiced and quiet >= 0.6) or end - start >= 24 * SR:
            if voiced:
                out.append((start, end))
            start, voiced, quiet = end, False, 0.0
    if voiced:
        out.append((start, len(scores) * frame))
    return out


DETECTORS = {'site': site, 'loudness': loudness, 'earshot': earshot_det, 'silero': silero, 'webrtc': webrtc, 'ours': earshot_det}


def segments(frame, scores, threshold):
    """[(start, end)] in samples, by the live mode's rules."""
    sec = frame / SR
    pre, end_sil, min_sp, longest = round(0.5 / sec), round(1.0 / sec), int(np.ceil(0.25 / sec)), round(20 / sec)
    out, start, spoke, quiet = [], None, 0, 0
    for i, s in enumerate(scores):
        on = s >= threshold
        if start is None:
            if on:
                start, spoke, quiet = max(0, i - pre, out[-1][1] // frame if out else 0), 1, 0
            continue
        spoke += on
        quiet = 0 if on else quiet + 1
        if quiet >= end_sil or i - start >= longest:
            if spoke >= min_sp:
                out.append((start * frame, (i + 1) * frame))
            start = None
    if start is not None and spoke >= min_sp:
        out.append((start * frame, len(scores) * frame))
    return out


def measure(segs, truth):
    heard = np.zeros(len(truth) * 160, bool)
    for a, b in segs:
        heard[a:b] = True
    heard = heard[:len(truth) * 160].reshape(len(truth), 160).mean(axis=1) > 0.5
    # speech as the engine would group it: pauses under 1 s belong to one sentence
    idx = np.flatnonzero(truth)
    cuts = np.flatnonzero(np.diff(idx) > 100)
    groups = list(zip(idx[np.r_[0, cuts + 1]], idx[np.r_[cuts, len(idx) - 1]] + 1))
    near = np.zeros(len(truth), bool)
    for a, b in groups:
        near[max(0, a - 50):b + 100] = True     # the pre-roll and the 1 s wait are expected
    late, never = [], 0
    for a, b in groups:
        ends = [e // 160 for s, e in segs if s // 160 < b and e // 160 > a]
        if ends:
            late.append((max(ends) - b) / 100)
        else:
            never += 1
    minutes = len(truth) / 6000
    return {'speechLostPct': round(100 * float((truth & ~heard).sum() / truth.sum()), 2),
            'noiseSentSecPerMin': round(float((heard & ~near).sum()) / 100 / minutes, 2),
            'sentences': len(groups), 'segments': len(segs), 'sentencesMissed': never,
            'endDelayMedian': round(float(np.median(late)), 2) if late else None,
            'endDelayP90': round(float(np.percentile(late, 90)), 2) if late else None}


def run(detector, condition):
    x, truth = audio_for(condition)
    t = time.perf_counter()
    frame, scores = DETECTORS[detector](x)
    took = time.perf_counter() - t
    binary = detector in ('loudness', 'webrtc', 'site')
    if detector == 'ours':
        results = {f'{th}/{near}': measure(segments(frame, ours(x, scores, th, near), 0.5), truth) for th in (0.6, 0.75, 0.9) for near in (0.3, 0.5, 0.7)}
    else:
        results = {str(th): measure(site_segments(frame, scores) if detector == 'site' else segments(frame, scores, th), truth) for th in ([0.5] if binary else [0.2, 0.35, 0.5, 0.7])}
    out = {'detector': detector, 'condition': condition, 'audioSecs': round(len(x) / SR, 1), 'msPerSecond': round(1000 * took / (len(x) / SR), 3),
           'thresholds': results}
    json.dump(out, open('result.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    prepare() if sys.argv[1] == 'prepare' else run(sys.argv[2], sys.argv[3])
