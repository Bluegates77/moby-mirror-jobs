#!/usr/bin/env python3
"""Face-recognition benchmark for the site's on-device face grouping (see README.md).

  bench.py units                          list the work units (model x dataset x condition)
  bench.py prepare [--models a,b] [--no-data]   download models + datasets into $FB_WORK (default ./work)
  bench.py run --shard I --of N --out shard_I.json   run the units with index % N == I (downloads what it needs)
  bench.py merge shard_*.json [--out-dir DIR]        write results.json and RESULTS.md

Only needs: numpy, opencv-python-headless, onnxruntime, pillow, scikit-learn (pip) and the standard library.
Everything random is seeded (SEED + crc32 of names), so every shard sees exactly the same degraded pictures.
"""
import argparse, csv, glob, json, math, os, re, sys, time, zlib, urllib.request, urllib.parse, concurrent.futures as cf
import numpy as np, cv2

WORK = os.environ.get('FB_WORK', os.path.join(os.getcwd(), 'work'))
SEED = 20261205
HF = 'https://huggingface.co'
cv2.setNumThreads(1)

# ---------------------------------------------------------------- models
# order: channel order the network was trained on, found by trying both on 600 CPLFW pairs (see README); norm: 'sym' = (x-127.5)/127.5, 'raw' = 0..255
# lic / commercial: read from each model's own repository page (see RESULTS.md, "Licences"); comm True = commercial use allowed
def M(name, repo, rt, f, lic, comm, note, order='rgb', norm='sym'):
    return dict(name=name, repo=repo, rt=rt, file=f, lic=lic, comm=comm, note=note, order=order, norm=norm)
A = 'Middle-child/moby-public-assets'
MODELS = [
 M('edgeface_xxs', A, 'dataset', 'moby-models/face/otroshi__edgeface/edgeface_xxs.onnx', 'BSD-3-Clause', True, 'EdgeFace XXS (Idiap); trained on WebFace12M'),
 M('edgeface_xs', A, 'dataset', 'moby-models/face/otroshi__edgeface/edgeface_xs_gamma_06.onnx', 'BSD-3-Clause', True, 'EdgeFace XS gamma 0.6'),
 M('edgeface_s', A, 'dataset', 'moby-models/face/otroshi__edgeface/edgeface_s_gamma_05.onnx', 'BSD-3-Clause', True, 'EdgeFace S gamma 0.5'),
 M('edgeface_base', A, 'dataset', 'moby-models/face/otroshi__edgeface/edgeface_base.onnx', 'BSD-3-Clause', True, 'EdgeFace Base'),
 M('sface', 'opencv/face_recognition_sface', 'model', 'face_recognition_sface_2021dec.onnx', 'Apache-2.0', True, 'SFace (OpenCV Zoo)', norm='raw'),
 M('sface_int8', 'opencv/face_recognition_sface', 'model', 'face_recognition_sface_2021dec_int8.onnx', 'Apache-2.0', True, 'SFace int8 (OpenCV Zoo)', norm='raw'),
 M('auraface_r100', 'fal/AuraFace-v1', 'model', 'glintr100.onnx', 'Apache-2.0', True, 'AuraFace-v1 (iResNet100, trained on licensed/permissive data)'),
 M('adaface_ir18', 'yakhyo/uniface-weights', 'model', 'adaface_ir_18.onnx', 'AdaFace licence: pretrained models non-commercial research only, commercial use needs an MSU licence (code MIT)', False, 'AdaFace IR-18 (mirror)', order='bgr'),
 M('adaface_ir50', 'yakhyo/uniface-weights', 'model', 'adaface_ir_50.onnx', 'AdaFace licence: pretrained models non-commercial research only, commercial use needs an MSU licence (code MIT)', False, 'AdaFace IR-50 (mirror)', order='bgr'),
 M('adaface_ir101', 'yakhyo/uniface-weights', 'model', 'adaface_ir_101.onnx', 'AdaFace licence: pretrained models non-commercial research only, commercial use needs an MSU licence (code MIT)', False, 'AdaFace IR-101 (mirror)', order='bgr'),
 M('w600k_r50', 'immich-app/buffalo_l', 'model', 'recognition/model.onnx', 'InsightFace non-commercial research only', False, 'buffalo_l recognition = w600k_r50'),
 M('w600k_mbf', 'immich-app/buffalo_s', 'model', 'recognition/model.onnx', 'InsightFace non-commercial research only', False, 'buffalo_s recognition = w600k_mbf (MobileFaceNet)'),
 M('glint360k_r100', 'immich-app/antelopev2', 'model', 'recognition/model.onnx', 'InsightFace non-commercial research only', False, 'antelopev2 recognition = glint360k iResNet100'),
 M('lvface_t', 'bytedance-research/LVFace', 'model', 'LVFace-T_Glint360K/LVFace-T_Glint360K.onnx', 'MIT (model card + code); trained on Glint360K, whose own terms were not verified', None, 'LVFace-T (ViT-tiny, ICCV 2025)'),
 M('lvface_s', 'bytedance-research/LVFace', 'model', 'LVFace-S_Glint360K/LVFace-S_Glint360K.onnx', 'MIT (model card + code); trained on Glint360K, whose own terms were not verified', None, 'LVFace-S'),
 M('lvface_b', 'bytedance-research/LVFace', 'model', 'LVFace-B_Glint360K/LVFace-B_Glint360K.onnx', 'MIT (model card + code); trained on Glint360K, whose own terms were not verified', None, 'LVFace-B'),
]
MODEL = {m['name']: m for m in MODELS}

# ---------------------------------------------------------------- data
DATASETS = {'cplfw': ('marcelohaps/cplfw', 'train/'), 'calfw': ('marcelohaps/calfw', 'aligned/')}
CONDS = ['clean', 'blur', 'motion', 'noise', 'jpeg', 'lowres', 'occlusion', 'half']
FG_DUP, FG_OUT, FG_PAIR = 0.97, 0.08, 0.12     # same constants as src/parts/facegroup.js
THRS = [round(0.10 + 0.025 * i, 3) for i in range(0, 37)]   # 0.10 .. 1.00 (cosine) sweep for grouping


def http(url, dst=None, tries=14):
    tok = os.environ.get('HF_TOKEN', '').strip()
    for t in range(tries):
        try:
            hdr = {'User-Agent': 'face-bench'}
            if tok and url.startswith(HF + '/'): hdr['Authorization'] = 'Bearer ' + tok   # only ever sent to huggingface.co (our dataset is gated: anonymous reads get 401)
            req = urllib.request.Request(url, headers=hdr)
            with urllib.request.urlopen(req, timeout=120) as r:
                b = r.read()
            if dst:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst + '.part', 'wb') as f: f.write(b)
                os.replace(dst + '.part', dst)
            return b
        except Exception as e:
            code = getattr(e, 'code', None)
            if t == tries - 1 or (code and 400 <= code < 500 and code not in (408, 429)): raise   # a refusal (401, 403, 404) never gets better by waiting: stop at once (it used to retry for 25 minutes per model)
            ra = getattr(e, 'headers', None) and e.headers.get('Retry-After')
            time.sleep(min(120, float(ra) if ra and ra.replace('.', '').isdigit() else 5 + 10 * t))


def ensure_model(name):
    m = MODEL[name]; dst = os.path.join(WORK, 'models', name + '.onnx')
    if not os.path.exists(dst):
        pre = 'datasets/' if m['rt'] == 'dataset' else ''
        http('%s/%s%s/resolve/main/%s' % (HF, pre, m['repo'], m['file']), dst)
    return dst


def ensure_data(ds):
    """the pictures come by git + git-lfs (one clone, one batched LFS download): fetching 36,000 files one by one through
    /resolve/ is rate limited by Hugging Face (HTTP 429) and never finished"""
    import subprocess, shutil
    repo, sub = DATASETS[ds]; d = os.path.join(WORK, 'data', ds)
    if os.path.exists(os.path.join(d, '.done')): return d
    for t in range(5):
        try:
            shutil.rmtree(d, ignore_errors=True); os.makedirs(os.path.dirname(d), exist_ok=True)
            subprocess.run(['git', 'clone', '--depth', '1', '-q', '%s/datasets/%s' % (HF, repo), d], check=True, timeout=900)
            subprocess.run(['git', 'lfs', 'pull', '-I', sub + '*'], cwd=d, check=True, timeout=3000)
            n = glob.glob(os.path.join(d, sub, 'images', '*', '*.jpg'))
            bad = [p for p in n[:50] if open(p, 'rb').read(4) != b'\xff\xd8\xff\xe0' and open(p, 'rb').read(2) != b'\xff\xd8']
            if not n or bad: raise RuntimeError('pictures missing or still LFS pointers: %d files, %d bad' % (len(n), len(bad)))
            open(os.path.join(d, '.done'), 'w').write('1'); return d
        except Exception as e:
            print('data attempt', t, 'failed:', e, flush=True)
            if t == 4: raise
            time.sleep(30 * (t + 1))


_DS = {}
def load_ds(ds):
    """-> dict(names=[filename], ident=[identity], path=[abs path], pairs=[(fold,same,ia,ib)]) with images indexed by position"""
    if ds in _DS: return _DS[ds]
    d = ensure_data(ds); sub = DATASETS[ds][1]
    paths = sorted(glob.glob(os.path.join(d, sub, 'images', '*', '*.jpg')))
    names = [os.path.basename(p) for p in paths]; idx = {n: i for i, n in enumerate(names)}
    ident = [re.sub(r'_\d+\.jpg$', '', n) for n in names]
    pairs = []
    with open(os.path.join(d, 'pairs.csv')) as f:
        for r in csv.DictReader(f):
            a, b = os.path.basename(r['image_a']), os.path.basename(r['image_b'])
            if a in idx and b in idx: pairs.append((int(r['fold_id']), int(r['is_same']), idx[a], idx[b]))
    _DS[ds] = dict(names=names, ident=ident, paths=paths, pairs=pairs); return _DS[ds]


def read112(p):
    im = cv2.imread(p, cv2.IMREAD_COLOR)           # BGR
    if im is None: raise RuntimeError('cannot read ' + p)
    if im.shape[:2] == (224, 224): im = im[56:168, 56:168].copy()   # these 224 px files are the 112 px ArcFace-aligned face (eyes at y=51.7, x=38/73 after this crop; checked with YuNet on 300 files) centred on a 2x canvas
    if im.shape[:2] != (112, 112): im = cv2.resize(im, (112, 112), interpolation=cv2.INTER_AREA)
    return im


def bag_indices():
    """The mixed bag: up to 260 identities with 3..8 pictures each (cross-pose, CPLFW) + 300 identities with 1 picture (the one-offs of any real photo library)."""
    d = load_ds('cplfw'); rng = np.random.RandomState(SEED)
    by = {}
    for i, n in enumerate(d['ident']): by.setdefault(n, []).append(i)
    multi = sorted(k for k, v in by.items() if len(v) >= 3); single = sorted(k for k, v in by.items() if len(v) == 1)
    if len(multi) < 20: raise RuntimeError('mixed bag: only %d identities with 3+ pictures; the group test would be empty' % len(multi))
    pm = [multi[i] for i in rng.permutation(len(multi))[:260]]; ps = [single[i] for i in rng.permutation(len(single))[:300]]
    idx = []
    for k in pm: idx += sorted(rng.permutation(by[k])[:8].tolist())
    for k in ps: idx += by[k]
    idx = [idx[i] for i in rng.permutation(len(idx))]           # gallery order is random
    return idx, [d['ident'][i] for i in idx]


# ---------------------------------------------------------------- degradations (all deterministic)
def degrade(im, cond, key):
    """im: 112x112 BGR uint8. key: stable integer per picture. Returns a degraded copy."""
    if cond == 'clean': return im
    rng = np.random.RandomState((SEED + zlib.crc32(cond.encode()) + key * 7919) % (2 ** 32))
    if cond == 'blur':
        return cv2.GaussianBlur(im, (0, 0), rng.uniform(2.0, 3.5))
    if cond == 'motion':
        L = int(rng.randint(9, 17)); k = np.zeros((L, L), np.float32); k[L // 2, :] = 1
        c = (L / 2 - .5, L / 2 - .5); R = cv2.getRotationMatrix2D(c, rng.uniform(0, 180), 1)
        k = cv2.warpAffine(k, R, (L, L)); k /= max(k.sum(), 1e-6)
        return cv2.filter2D(im, -1, k, borderType=cv2.BORDER_REFLECT)
    if cond == 'noise':
        n = rng.normal(0, rng.uniform(20, 35), im.shape); return np.clip(im.astype(np.float32) + n, 0, 255).astype(np.uint8)
    if cond == 'jpeg':
        q = int(rng.randint(10, 26)); ok, b = cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, q]); return cv2.imdecode(b, cv2.IMREAD_COLOR)
    if cond == 'lowres':
        s = int(rng.randint(24, 41)); sm = cv2.resize(im, (s, s), interpolation=cv2.INTER_AREA); return cv2.resize(sm, (112, 112), interpolation=cv2.INTER_LINEAR)
    if cond == 'occlusion':
        o = im.copy(); kind = rng.randint(0, 3)
        if kind == 0: o[36:62, 8:104] = 20                               # dark glasses band
        elif kind == 1: o[66:112, 14:98] = 150                           # mask over nose and mouth
        else:
            w, h = int(rng.randint(36, 56)), int(rng.randint(36, 56)); x, y = int(rng.randint(0, 112 - w)), int(rng.randint(0, 112 - h)); o[y:y + h, x:x + w] = int(rng.randint(0, 256))   # a random patch (hand, object)
        return o
    if cond == 'half':
        o = im.copy(); side = rng.randint(0, 4)                          # left, right, top or bottom half cut off
        if side == 0: o[:, :56] = 0
        elif side == 1: o[:, 56:] = 0
        elif side == 2: o[:56] = 0
        else: o[56:] = 0
        return o
    raise ValueError(cond)


# ---------------------------------------------------------------- embedding
_SESS = {}
def session(name):
    if name not in _SESS:
        import onnxruntime as ort
        o = ort.SessionOptions(); o.intra_op_num_threads = int(os.environ.get('FB_THREADS', os.cpu_count() or 2)); o.log_severity_level = 3
        _SESS[name] = ort.InferenceSession(ensure_model(name), o, providers=['CPUExecutionProvider'])
    return _SESS[name]


def prep(ims, m):
    x = np.stack(ims)                                # N,112,112,3 BGR
    if m['order'] == 'rgb': x = x[..., ::-1]
    x = x.astype(np.float32)
    if m['norm'] == 'sym': x = (x - 127.5) / 127.5
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def embed(name, ims, bs=32):
    m = MODEL[name]; s = session(name); inp = s.get_inputs()[0].name; out = []
    fixed = isinstance(s.get_inputs()[0].shape[0], int) and s.get_inputs()[0].shape[0] == 1
    for i in range(0, len(ims), 1 if fixed else bs):
        x = prep(ims[i:i + (1 if fixed else bs)], m); o = s.run(None, {inp: x})[0]; out.append(np.asarray(o, np.float32).reshape(len(x), -1))
    e = np.concatenate(out); return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)


# ---------------------------------------------------------------- verification metrics
def verify(emb, pairs, tar_fars=(1e-3, 1e-2)):
    f = np.array([p[0] for p in pairs]); y = np.array([p[1] for p in pairs]); sc = np.array([float(emb[p[2]] @ emb[p[3]]) for p in pairs])
    accs = []
    for k in sorted(set(f)):
        tr, te = f != k, f == k; cand = np.unique(sc[tr]); best, bt = -1, 0
        for t in np.concatenate([[cand.min() - 1e-6], (cand[1:] + cand[:-1]) / 2, [cand.max() + 1e-6]]) if len(cand) < 2500 else np.quantile(cand, np.linspace(0, 1, 1500)):
            a = ((sc[tr] >= t) == (y[tr] == 1)).mean()
            if a > best: best, bt = a, t
        accs.append(((sc[te] >= bt) == (y[te] == 1)).mean())
    neg = np.sort(sc[y == 0])[::-1]; pos = sc[y == 1]; r = {'acc': float(np.mean(accs)), 'acc_std': float(np.std(accs)), 'folds': len(accs), 'pairs': len(pairs)}
    for far in tar_fars:
        k = int(math.floor(far * len(neg)))
        if k < 1: continue                       # not resolvable with this many negatives
        t = neg[k - 1]; r['tar@far=%g' % far] = float((pos > t).mean())
    r['same_mean'] = float(pos.mean()); r['diff_mean'] = float(neg.mean())
    return r


# ---------------------------------------------------------------- grouping (port of fgGroups in src/parts/facegroup.js)
def fg_groups(E, thr0):
    """E: unit vectors in gallery order. Returns label per face (-1 = not in a person: once / unsure)."""
    thr = thr0; thrM = thr0 + 0.07; n, d = E.shape
    cl = []   # dict(sum, mean, keys(list of idx), uniq(list of idx))
    means = np.zeros((n, d), np.float32); k = 0     # row i = mean of cluster i
    for i in range(n):
        e = E[i]
        if k:
            s = means[:k] @ e; bi = int(np.argmax(s)); best = float(s[bi])
        else: best = -1
        if k and best >= thr:
            c = cl[bi]; c['sum'] += e; nm = np.linalg.norm(c['sum']) or 1; means[bi] = c['sum'] / nm; c['mean'] = means[bi]; c['keys'].append(i)
            if not any(float(e @ E[j]) >= FG_DUP for j in c['uniq']): c['uniq'].append(i)
        else:
            cl.append({'sum': e.copy(), 'mean': e.copy(), 'keys': [i], 'uniq': [i]}); means[k] = e; k += 1
    # merge pass: clusters whose centres are closer than thr+0.07 join (restart after each merge, as in the page)
    while True:
        if len(cl) < 2: break
        Mx = np.stack([c['mean'] for c in cl]); S = Mx @ Mx.T; np.fill_diagonal(S, -1); S = np.triu(S)
        i, j = np.unravel_index(int(np.argmax(S)), S.shape)
        if S[i, j] < thrM: break
        a, b = cl[i], cl[j]; a['sum'] = a['sum'] + b['sum']; a['mean'] = a['sum'] / (np.linalg.norm(a['sum']) or 1); a['keys'] += b['keys']
        for u in b['uniq']:
            if not any(float(E[u] @ E[v]) >= FG_DUP for v in a['uniq']): a['uniq'].append(u)
        del cl[j]
    for c in cl:   # a face far from the centre of its group leaves
        if len(c['uniq']) < 3: continue
        mean = c['mean']
        for _ in range(2):
            keep = [u for u in c['uniq'] if float(E[u] @ mean) >= thr0 - FG_OUT]
            if len(keep) == len(c['uniq']) or len(keep) < 2: break
            c['uniq'] = keep; sm = E[keep].sum(0); mean = sm / (np.linalg.norm(sm) or 1); c['mean'] = mean; c['keys'] = list(keep)
    lab = -np.ones(n, int); p = 0
    for c in sorted(cl, key=lambda c: -len(c['uniq'])):
        if len(c['uniq']) >= 3 or (len(c['uniq']) == 2 and float(E[c['uniq'][0]] @ E[c['uniq'][1]]) >= thr0 + FG_PAIR):
            for kx in c['keys']: lab[kx] = p
            p += 1
    return lab


def dbscan_groups(E, thr):
    """Immich-style density grouping: DBSCAN on cosine distance, eps = 1 - thr, at least 3 faces; noise = not in a person."""
    from sklearn.cluster import DBSCAN
    return DBSCAN(eps=max(1e-4, 1.0 - thr), min_samples=3, metric='cosine', algorithm='brute').fit(E).labels_


def pair_scores(truth, lab):
    """Pairwise precision / recall over ALL faces: a face outside a person counts as a group of its own (so a missed face costs recall, never precision)."""
    t = np.unique(truth, return_inverse=True)[1]; l = lab.copy(); nxt = l.max() + 1 if len(l) else 0
    for i in np.where(l < 0)[0]: l[i] = nxt; nxt += 1
    c2 = lambda x: x * (x - 1) / 2.0
    key = t.astype(np.int64) * (l.max() + 2) + l; _, cnt = np.unique(key, return_counts=True); tp = c2(cnt).sum()
    pp = c2(np.bincount(l)).sum(); tt = c2(np.bincount(t)).sum()
    prec = tp / pp if pp else 1.0; rec = tp / tt if tt else 0.0
    people = len(set(lab[lab >= 0].tolist())); true_multi = sum(1 for v in np.bincount(t) if v >= 3)
    return dict(precision=float(prec), recall=float(rec), groups=int(people), in_groups=int((lab >= 0).sum()), true_ids_ge3=int(true_multi))


# ---------------------------------------------------------------- work units
def units():
    u = []
    for m in MODELS:
        n = m['name']
        u.append((n, 'cplfw', 'clean')); u.append((n, 'calfw', 'clean'))
        for c in CONDS[1:]: u.append((n, 'cplfw', c))          # degraded verification on 1,200 pairs
        for c in CONDS: u.append((n, 'bag', c))                # grouping on every condition
        u.append((n, 'speed', 'clean'))
    return u


def run_unit(name, ds, cond):
    t0 = time.time(); r = dict(model=name, dataset=ds, cond=cond)
    if ds == 'speed':
        d = load_ds('cplfw'); ims = [read112(d['paths'][i]) for i in range(0, 160, 2)]; s = session(name); m = MODEL[name]; inp = s.get_inputs()[0].name
        import onnxruntime as ort
        x = [prep([im], m) for im in ims]
        for v in x[:10]: s.run(None, {inp: v})
        t = time.perf_counter()
        for v in x: s.run(None, {inp: v})
        r['ms_per_face'] = (time.perf_counter() - t) / len(x) * 1000; r['threads'] = int(os.environ.get('FB_THREADS', os.cpu_count() or 2)); r['cpu'] = os.cpu_count()
        r['size_mb'] = os.path.getsize(ensure_model(name)) / 1e6
    elif ds == 'bag':
        idx, truth = bag_indices(); d = load_ds('cplfw')
        ims = [degrade(read112(d['paths'][i]), cond, i) for i in idx]; E = embed(name, ims); truth = np.array(truth)
        r['faces'] = len(idx); r['identities'] = len(set(truth.tolist())); r['sweep'] = {'greedy': {}, 'dbscan': {}}
        for t in THRS:
            r['sweep']['greedy'][str(t)] = pair_scores(truth, fg_groups(E, t)); r['sweep']['dbscan'][str(t)] = pair_scores(truth, dbscan_groups(E, t))
    else:
        d = load_ds(ds); pairs = d['pairs']
        if cond != 'clean':                                                   # degraded: 60 same + 60 different pairs from each of the 10 folds (1,200 pairs, still 10-fold)
            cnt = {}; keep = []
            for p in pairs:
                k = (p[0], p[1]); cnt[k] = cnt.get(k, 0) + 1
                if cnt[k] <= 60: keep.append(p)
            pairs = keep
        need = sorted({p[2] for p in pairs} | {p[3] for p in pairs}); pos = {i: k for k, i in enumerate(need)}
        ims = [degrade(read112(d['paths'][i]), cond, i) for i in need]; E = embed(name, ims)
        r.update(verify(E, [(f, y, pos[a], pos[b]) for f, y, a, b in pairs]))
    r['seconds'] = round(time.time() - t0, 1); return r


def cmd_run(a):
    U = units(); mine = [u for i, u in enumerate(U) if i % a.of == a.shard]; out = []
    if os.path.exists(a.out):
        out = json.load(open(a.out))['results']
    done = {(r['model'], r['dataset'], r['cond']) for r in out}
    for u in mine:
        if u in done: continue
        r = None
        for att in range(4):                                              # a model download that is refused for a moment (Hugging Face throttles many runners at once) is tried again, never recorded as a result
            try: r = run_unit(*u); break
            except Exception as e:
                r = dict(model=u[0], dataset=u[1], cond=u[2], error=repr(e)[:300])
                if att < 3: time.sleep(45 * (att + 1) + int(a.shard) * 3)
        out.append(r); print(json.dumps({k: v for k, v in r.items() if k != 'sweep'}), flush=True)
        json.dump({'shard': a.shard, 'of': a.of, 'results': out}, open(a.out, 'w'))
    json.dump({'shard': a.shard, 'of': a.of, 'results': out}, open(a.out, 'w'))
    bad = [r for r in out if 'error' in r]
    if bad: print('UNITS WITH ERRORS: %d of %d, first: %s' % (len(bad), len(out), bad[0]['error']), flush=True); sys.exit(1)


def cmd_prepare(a):
    names = a.models.split(',') if a.models else [m['name'] for m in MODELS]
    for n in names:
        try: ensure_model(n); print('model ok', n, flush=True)
        except Exception as e: print('model FAIL', n, repr(e)[:150], flush=True)
    if not a.no_data:
        for ds in DATASETS: ensure_data(ds); print('data ok', ds, flush=True)


# ---------------------------------------------------------------- merge
def choose(res, model, method, min_prec=0.97):
    """One threshold per model: the lowest cosine threshold at which the pairwise precision is >= min_prec on the clean bag AND on average over all conditions
    (and, when no such threshold exists, the one with the best average precision). Recall = mean over conditions."""
    bag = {r['cond']: r for r in res if r['model'] == model and r['dataset'] == 'bag' and 'sweep' in r}
    if 'clean' not in bag: return None
    best = None; fallback = None
    for t in THRS:
        k = str(t); rows = {c: bag[c]['sweep'][method][k] for c in bag}
        mp = float(np.mean([v['precision'] for v in rows.values()])); mr = float(np.mean([v['recall'] for v in rows.values()]))
        cand = dict(thr=t, clean=rows['clean'], mean_precision=mp, mean_recall=mr, worst_precision=min(v['precision'] for v in rows.values()), per_cond=rows)
        if rows['clean']['precision'] >= min_prec and mp >= min_prec:
            if best is None or mr > best['mean_recall']: best = cand
        if fallback is None or mp > fallback['mean_precision']: fallback = cand
    out = best or fallback; out['meets_precision'] = best is not None; return out


def cmd_merge(a):
    res = []
    for f in a.files:
        for g in glob.glob(f): res += json.load(open(g))['results']
    err = [r for r in res if 'error' in r]; res = [r for r in res if 'error' not in r]
    table = []
    for m in MODELS:
        n = m['name']; R = lambda ds, c: next((r for r in res if r['model'] == n and r['dataset'] == ds and r['cond'] == c), None)
        sp = R('speed', 'clean'); row = dict(model=n, note=m['note'], licence=m['lic'], commercial_ok=m['comm'], size_mb=(sp or {}).get('size_mb'), ms_per_face=(sp or {}).get('ms_per_face'))
        for ds in ('cplfw', 'calfw'):
            r = R(ds, 'clean')
            if r: row[ds + '_acc'] = r['acc']; row[ds + '_tar_far1e-3'] = r.get('tar@far=0.001')
        for c in CONDS[1:]:
            r = R('cplfw', c)
            if r: row['ver_' + c] = r['acc']
        v = [row['ver_' + c] for c in CONDS[1:] if row.get('ver_' + c) is not None]; row['ver_degraded_mean'] = float(np.mean(v)) if v else None
        for meth in ('greedy', 'dbscan'):
            ch = choose(res, n, meth)
            if ch: row['group_' + meth] = ch
        table.append(row)
    final = dict(seed=SEED, thresholds=THRS, models=table, errors=err, cpu_note='ms per face: batch 1, FB_THREADS threads, on the machine that ran the speed unit (see results)')
    od = a.out_dir; os.makedirs(od, exist_ok=True)
    json.dump(final, open(os.path.join(od, 'results.json'), 'w'), indent=1)
    open(os.path.join(od, 'RESULTS_table.md'), 'w').write(render(table, err))
    print(render(table, err))


def pct(x, d=1): return '-' if x is None else ('%.' + str(d) + 'f') % (100 * x)


def render(table, err):
    L = ['| Model | Licence | Commercial OK | Size MB | ms/face | CPLFW | CALFW | TAR@1e-3 (CPLFW) | Degraded ver. mean | Group thr | Precision | Recall | Worst-cond precision | Groups (true>=3) |', '|' + '---|' * 14]
    for r in sorted(table, key=lambda r: -(r.get('group_greedy', {}).get('mean_recall', 0))):
        g = r.get('group_greedy')
        L.append('| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
            r['model'], r['licence'], {True: 'yes', False: 'NO', None: '?'}[r['commercial_ok']], '-' if r['size_mb'] is None else '%.0f' % r['size_mb'], '-' if r['ms_per_face'] is None else '%.1f' % r['ms_per_face'],
            pct(r.get('cplfw_acc')), pct(r.get('calfw_acc')), pct(r.get('cplfw_tar_far1e-3')), pct(r.get('ver_degraded_mean')),
            g and g['thr'], g and pct(g['mean_precision']), g and pct(g['mean_recall']), g and pct(g['worst_precision']), g and '%d (%d)' % (g['clean']['groups'], g['clean']['true_ids_ge3'])))
    if err: L.append('\nErrors: ' + '; '.join('%s/%s/%s %s' % (e['model'], e['dataset'], e['cond'], e['error']) for e in err))
    return '\n'.join(L)


def main():
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest='cmd', required=True)
    s.add_parser('units')
    a = s.add_parser('prepare'); a.add_argument('--models'); a.add_argument('--no-data', action='store_true')
    a = s.add_parser('run'); a.add_argument('--shard', type=int, required=True); a.add_argument('--of', type=int, required=True); a.add_argument('--out', required=True)
    a = s.add_parser('merge'); a.add_argument('files', nargs='+'); a.add_argument('--out-dir', default='.')
    a = p.parse_args()
    if a.cmd == 'units':
        U = units(); print(len(U), 'units'); [print(i, *u) for i, u in enumerate(U)]
    elif a.cmd == 'prepare': cmd_prepare(a)
    elif a.cmd == 'run': cmd_run(a)
    elif a.cmd == 'merge': cmd_merge(a)


if __name__ == '__main__': main()
