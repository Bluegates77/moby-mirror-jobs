#!/usr/bin/env python3
"""The hard public tests for the face models (the sequel to bench.py).

  hard.py data  [--splits 3]          download and prepare CFP-FP, AgeDB-30 and IJB-A into $FB_WORK/hard
  hard.py run --model NAME --out f.json
  hard.py merge f1.json f2.json ... --out-dir DIR

Why these three (the hardest sets we can legally download without a request form; IJB-C needs a NIST request):
  CFP-FP    frontal against profile faces (7,000 pairs, 10 folds)
  AgeDB-30  the same person 30 years apart (6,000 pairs, 10 folds)
  IJB-A     stills and VIDEO FRAMES, templates of several pictures, official 1:1 protocol, TAR at low false-accept rates
            (the "hard" end: motion blur, extreme pose, tiny faces). Splits 1..N of the 10 official ones.
Faces in IJB-A are found with YuNet (the detector the site uses) and straightened on its five landmarks, so this also tests
detection -> alignment -> recognition as the site does it. A picture where YuNet finds nothing is left out for EVERY model alike.
"""
import argparse, csv, glob, io, json, math, os, sys, tarfile, time
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench
from bench import WORK, HF, http, embed, MODELS, MODEL

HD = os.path.join(WORK, 'hard')
PQ = 'https://huggingface.co/datasets/cat-claws/face-verification/resolve/main/data/'
PAIRSETS = {'cfp_fp': 'cfp_fp-00000-of-00001-b24730458d082e8b.parquet', 'agedb_30': 'agedb_30-00000-of-00001-a951a9443360b4cd.parquet'}
YUNET = HF + '/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx'
REF5 = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
IJB = HF + '/datasets/marcelohaps/ijb-a'
HARD_MODELS = ['lvface_b', 'lvface_s', 'adaface_ir101', 'adaface_ir50', 'glint360k_r100', 'w600k_r50', 'edgeface_base', 'sface']


def decode(b):
    im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    return im if im.shape[:2] == (112, 112) else cv2.resize(im, (112, 112), interpolation=cv2.INTER_AREA)


def prep_pairs(ds):
    import pyarrow.parquet as pq
    dst = os.path.join(HD, ds + '.parquet'); http(PQ + PAIRSETS[ds], dst)
    t = pq.read_table(dst).to_pydict()
    a = np.stack([decode(x['bytes']) for x in t['image1']]); b = np.stack([decode(x['bytes']) for x in t['image2']])
    np.savez_compressed(os.path.join(HD, ds + '.npz'), a=a, b=b, y=np.array(t['target'], np.int8))
    print(ds, len(a), 'pairs', int(np.sum(t['target'])), 'same', flush=True)


def detector():
    p = os.path.join(HD, 'yunet.onnx')
    if not os.path.exists(p): http(YUNET, p)
    return cv2.FaceDetectorYN.create(p, '', (320, 320), 0.6, 0.3, 50)


def crop_face(det, im):
    """the largest face YuNet finds, straightened to 112 x 112; None if none"""
    h, w = im.shape[:2]; s = 1.0
    if max(h, w) > 800: s = 800 / max(h, w)
    elif max(h, w) < 160: s = 160 / max(h, w)
    if s != 1.0: im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    det.setInputSize((im.shape[1], im.shape[0])); _, f = det.detect(im)
    if f is None or not len(f): return None
    f = f[np.argmax(f[:, 2] * f[:, 3])]; pts = f[4:14].reshape(5, 2).astype(np.float32)
    M, _ = cv2.estimateAffinePartial2D(pts, REF5, method=cv2.LMEDS)
    if M is None: return None
    return cv2.warpAffine(im, M, (112, 112), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def prep_ijba(nsplits):
    import subprocess
    d = os.path.join(HD, 'ijba_repo')
    if not os.path.exists(os.path.join(d, '.done')):
        subprocess.run(['rm', '-rf', d]); env = dict(os.environ, GIT_LFS_SKIP_SMUDGE='1')
        subprocess.run(['git', 'clone', '--depth', '1', '-q', IJB, d], check=True, env=env, timeout=900)
        subprocess.run(['git', 'lfs', 'pull', '-I', 'img/*,frame.tar'], cwd=d, check=True, timeout=5400)
        open(os.path.join(d, '.done'), 'w').write('1')
    rows = {}; comps = {}
    for s in range(1, nsplits + 1):
        base = os.path.join(d, 'protocols/IJB-A_11_sets/split%d' % s)
        rows[s] = list(csv.DictReader(open(os.path.join(base, 'verify_metadata_%d.csv' % s))))
        comps[s] = [tuple(int(x) for x in r) for r in csv.reader(open(os.path.join(base, 'verify_comparisons_%d.csv' % s))) if r]
    files = sorted({r['FILE'] for s in rows for r in rows[s]}); det = detector(); crops = {}; miss = 0
    need_frames = {f for f in files if f.startswith('frame/')}
    tf = tarfile.open(os.path.join(d, 'frame.tar')); frames = {}
    for m in tf:
        if m.isfile() and ('frame/' + os.path.basename(m.name)) in need_frames:
            frames['frame/' + os.path.basename(m.name)] = tf.extractfile(m).read()
    print('ijba files', len(files), 'frames found', len(frames), '/', len(need_frames), flush=True)
    for i, f in enumerate(files):
        raw = frames.get(f)
        if raw is None:
            p = os.path.join(d, f)
            if not os.path.exists(p): miss += 1; continue
            raw = open(p, 'rb').read()
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if im is None: miss += 1; continue
        c = crop_face(det, im)
        if c is None: miss += 1; continue
        crops[f] = c
        if i % 2000 == 0: print(' detected', i, len(crops), flush=True)
    names = sorted(crops); idx = {f: i for i, f in enumerate(names)}
    meta = {str(s): dict(rows=[[int(r['TEMPLATE_ID']), int(r['SUBJECT_ID']), int(r['MEDIA_ID']), idx[r['FILE']]] for r in rows[s] if r['FILE'] in idx],
                         comps=comps[s]) for s in rows}
    np.savez_compressed(os.path.join(HD, 'ijba.npz'), crops=np.stack([crops[f] for f in names]))
    json.dump(dict(meta=meta, files=len(files), kept=len(names), missed=miss), open(os.path.join(HD, 'ijba.json'), 'w'))
    print('ijba: kept %d of %d pictures (no face found or missing: %d)' % (len(names), len(files), miss), flush=True)


def cmd_data(a):
    os.makedirs(HD, exist_ok=True)
    for ds in PAIRSETS: prep_pairs(ds)
    prep_ijba(a.splits)


def score_pairs(name, ds):
    z = np.load(os.path.join(HD, ds + '.npz')); n = len(z['y'])
    E = embed(name, list(z['a']) + list(z['b'])); y = z['y']
    pairs = [(min(9, i * 10 // n), int(y[i]), i, n + i) for i in range(n)]       # the official files list the pairs in ten consecutive folds
    r = bench.verify(E, pairs, tar_fars=(1e-3,)); return {k: r[k] for k in r if k in ('acc', 'acc_std', 'pairs', 'tar@far=0.001')}


def tpr_at(pos, neg, far):
    neg = np.sort(neg)[::-1]; k = int(math.floor(far * len(neg)))
    if k < 1: return None
    return float((pos > neg[k - 1]).mean())


def score_ijba(name):
    z = np.load(os.path.join(HD, 'ijba.npz')); E = embed(name, list(z['crops'])); info = json.load(open(os.path.join(HD, 'ijba.json')))
    per = {}; POS, NEG = [], []
    for s, m in info['meta'].items():
        tm = {}; subj = {}
        for tid, sid, mid, i in m['rows']: tm.setdefault(tid, {}).setdefault(mid, []).append(i); subj[tid] = sid
        T = {}
        for tid, media in tm.items():
            v = np.mean([np.mean(E[ix], axis=0) for ix in media.values()], axis=0); T[tid] = v / max(np.linalg.norm(v), 1e-9)
        pos, neg = [], []
        for a, b in m['comps']:
            if a not in T or b not in T: continue
            (pos if subj[a] == subj[b] else neg).append(float(T[a] @ T[b]))
        pos, neg = np.array(pos), np.array(neg); POS += pos.tolist(); NEG += neg.tolist()
        per[s] = dict(pos=len(pos), neg=len(neg), tar_1e2=tpr_at(pos, neg, 1e-2), tar_1e3=tpr_at(pos, neg, 1e-3))
    pos, neg = np.array(POS), np.array(NEG)
    return dict(per_split=per, pooled=dict(pos=len(pos), neg=len(neg), tar_1e2=tpr_at(pos, neg, 1e-2), tar_1e3=tpr_at(pos, neg, 1e-3), tar_1e4=tpr_at(pos, neg, 1e-4)),
                pictures_kept=info['kept'], pictures_total=info['files'])


def cmd_run(a):
    name = a.model; t0 = time.time(); r = dict(model=name, licence=MODEL[name]['lic'], commercial_ok=MODEL[name]['comm'])
    for ds in PAIRSETS: r[ds] = score_pairs(name, ds); print(name, ds, r[ds], flush=True)
    r['ijba'] = score_ijba(name); print(name, 'ijba', r['ijba']['pooled'], flush=True)
    r['seconds'] = round(time.time() - t0); json.dump(r, open(a.out, 'w'))


def cmd_merge(a):
    res = [json.load(open(f)) for g in a.files for f in glob.glob(g)]
    pct = lambda v: '-' if v is None else '%.1f' % (100 * v)
    L = ['| Model | Licence | Commercial OK | CFP-FP acc | CFP-FP TAR@1e-3 | AgeDB-30 acc | AgeDB-30 TAR@1e-3 | IJB-A TAR@1e-2 | IJB-A TAR@1e-3 | IJB-A TAR@1e-4 |', '|' + '---|' * 10]
    for r in sorted(res, key=lambda r: -(r['ijba']['pooled']['tar_1e3'] or 0)):
        p = r['ijba']['pooled']
        L.append('| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (r['model'], r['licence'][:60], {True: 'yes', False: 'NO', None: '?'}[r['commercial_ok']],
                 pct(r['cfp_fp']['acc']), pct(r['cfp_fp'].get('tar@far=0.001')), pct(r['agedb_30']['acc']), pct(r['agedb_30'].get('tar@far=0.001')), pct(p['tar_1e2']), pct(p['tar_1e3']), pct(p['tar_1e4'])))
    if res: L.append('\nIJB-A: %d of %d pictures kept (YuNet found a face); %d same-person and %d different-person comparisons pooled over the splits.' % (res[0]['ijba']['pictures_kept'], res[0]['ijba']['pictures_total'], res[0]['ijba']['pooled']['pos'], res[0]['ijba']['pooled']['neg']))
    os.makedirs(a.out_dir, exist_ok=True); open(os.path.join(a.out_dir, 'RESULTS_hard.md'), 'w').write('\n'.join(L)); json.dump(res, open(os.path.join(a.out_dir, 'results_hard.json'), 'w'), indent=1)
    print('\n'.join(L))


def main():
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest='cmd', required=True)
    a = s.add_parser('data'); a.add_argument('--splits', type=int, default=3)
    a = s.add_parser('run'); a.add_argument('--model', required=True); a.add_argument('--out', required=True)
    a = s.add_parser('merge'); a.add_argument('files', nargs='+'); a.add_argument('--out-dir', default='.')
    a = p.parse_args(); {'data': cmd_data, 'run': cmd_run, 'merge': cmd_merge}[a.cmd](a)


if __name__ == '__main__': main()
