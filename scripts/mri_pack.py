"""Packs the MRI cases of the scan library, the way ct_pack.py packs CT.
Only cases a medical professional diagnosed, graded or outlined are packed (SOURCES says who, per set).
The copied multiple sclerosis set (ms-lesion-mri) is NOT packed: its files carry no true orientation or pixel size (their headers
say one orientation for every scan, and the pictures show side views and quarter turns), so no side could be named for certain.
Env: KEY (glioma, spine, hcc), HF_TOKEN, optional DRY=1 (build and keep the check pictures, upload nothing).

A case is one or more sequences on ONE grid ([z][y][x], head first, front first, patient's right first). MRI values have no
unit, so each sequence is scaled to 0..4095 from its own brightness, and its window is taken from its own values.
Files: <id>.vol.gz (the main sequence), <id>.<key>.vol.gz (each other sequence), <id>.lab.gz (outlines), <id>.json, <id>.jpg."""
import collections, csv, gzip, hashlib, io, json, os, re, tarfile, time
import numpy as np
from PIL import Image
from scipy import ndimage
from huggingface_hub import CommitOperationAdd, HfApi
from ct_pack import (DRY, OUT, OUT_REPO, TOKEN, WORK, LIMIT, UA, Stream, at_spacing, code, colour, decode, fetch, gz,
                     rzip, say, spot, views, SRC_REPO)

OUT_DIR = 'scans/mri'
CHANGES = 'Turned to one orientation, cropped to the head or body, empty air cleared, brightness scaled, repacked.'
BY = 'https://creativecommons.org/licenses/by/4.0/'
BYSA = 'https://creativecommons.org/licenses/by-sa/4.0/'
SOURCES = {
    'glioma': dict(name='Medical Segmentation Decathlon, brain tumour', url='http://medicaldecathlon.com/', lic='CC BY-SA 4.0', licUrl=BYSA,
                   who='Board-certified neuroradiologists approved the tumour outlines.'),
    'spine': dict(name='SPIDER lumbar spine MRI', url='https://zenodo.org/records/10159290', lic='CC BY 4.0', licUrl=BY,
                  who='A musculoskeletal radiologist with 26 years of experience graded every disc level. Levels are counted from the bottom; the source gives them no anatomical names.'),
    'hcc': dict(name='LiverHccSeg', url='https://zenodo.org/records/8179129', lic='CC BY 4.0', licUrl=BY,
                who='Two board-certified abdominal radiologists read the images; the liver and tumours were outlined under their supervision (the first of the two sets of outlines is shown).'),
}


# ---------------------------------------------------------------- reading
def read(path_or_bytes, name='v.nii.gz'):
    """a volume file as a SimpleITK image"""
    import SimpleITK as sitk
    if isinstance(path_or_bytes, bytes):
        p = os.path.join(WORK, name)
        with open(p, 'wb') as f:
            f.write(path_or_bytes)
    else:
        p = path_or_bytes
    return sitk.ReadImage(p)


def turned(img):
    """[z][y][x] with head first, front first, patient's right first, and (dz, dy, dx) in mm"""
    import SimpleITK as sitk
    o = sitk.DICOMOrient(img, 'LPI')
    sx, sy, sz = o.GetSpacing()
    return np.ascontiguousarray(sitk.GetArrayFromImage(o)), (float(sz), float(sy), float(sx))


def onto(img, grid, nearest=False):
    """one image resampled onto another's grid, by where each dot is in the scanner"""
    import SimpleITK as sitk
    return sitk.Resample(img, grid, sitk.Transform(), sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear, 0.0, img.GetPixelID())


# ---------------------------------------------------------------- one packed case
def scaled(a):
    a = np.nan_to_num(a.astype(np.float32))
    a[a < 0] = 0
    top = float(np.percentile(a[a > 0], 99.7)) if (a > 0).any() else 0.0
    assert top > 0, 'an empty sequence'
    return np.clip(np.rint(a / top * 3000), 0, 4095).astype(np.int16)


def body_of(v, keep=None):
    """what is not empty air: brighter than the noise, holes filled slice by slice"""
    m = v > max(1, int(0.04 * np.percentile(v[v > 0], 98)))
    for z in range(m.shape[0]):
        m[z] = ndimage.binary_fill_holes(ndimage.binary_dilation(m[z], iterations=2))
    if keep is not None:
        m |= keep
    return m


def window_of(v):
    """[level, width] from the values themselves: the brightest tissue just inside white, and the typical tissue no brighter
    than mid-grey (a brain's T1, where most tissue sits near the top, would otherwise look washed out)"""
    vals = v[v > 0]
    lo, mid, hi = (float(q) for q in np.percentile(vals, (1, 50, 99.3))) if vals.size else (0.0, 1000.0, 3000.0)
    width = max(1.0, hi - lo, (mid - lo) / 0.55)
    return [int(round(lo + width / 2)), int(round(width))]


def pack(cid, seqs, sp, meta, lab=None, names=None, finding_labels=()):
    """seqs: [(key, name, float array [z][y][x])], the main one first; all on one grid with spacing sp (dz, dy, dx)"""
    src = SOURCES[meta['src']]   # a source that is not on the list stops here
    assert meta['h'] is False and meta.get('finding') and meta.get('title'), cid + ': an MRI case must name its defect'
    shape = seqs[0][2].shape
    assert len(shape) == 3 and min(shape) >= 8 and all(a.shape == shape for _, _, a in seqs), 'sequences differ: %r' % [a.shape for _, _, a in seqs]
    assert lab is None or lab.shape == shape, cid + ': outlines and scan differ %r %r' % (lab.shape, shape)
    vols = [scaled(a) for _, _, a in seqs]
    body = body_of(vols[0], None if lab is None else lab > 0)
    for v in vols[1:]:
        body |= v > max(1, int(0.04 * np.percentile(v[v > 0], 98)))
    vols = [np.where(body, v, np.int16(0)) for v in vols]
    zz, yy, xx = [np.flatnonzero(body.any(axis=a)) for a in ((1, 2), (0, 2), (0, 1))]
    cut = tuple(slice(max(0, q[0] - 2), min(shape[i], q[-1] + 3)) for i, q in enumerate((zz, yy, xx)))
    vols = [v[cut] for v in vols]
    if lab is not None:
        lab = lab[cut]
    base = tuple(float(s) for s in sp)
    new = None
    for s in (0, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.5, 1.7, 2.0):
        step = tuple(max(b, s) for b in base)
        if step == new:
            continue
        new = step
        out_v = [at_spacing(v, base, new, 1) for v in vols]
        sp2 = out_v[0][1]
        out_v = [v.astype(np.int16) for v, _ in out_v]
        if out_v[0].size > 60_000_000:
            continue
        blobs = [gz(code(v)) for v in out_v]
        say('  spacing', [round(q, 2) for q in sp2], 'shape', out_v[0].shape, ' '.join('%.1f MB' % (len(b) / 1e6) for b in blobs))
        if max(len(b) for b in blobs) <= LIMIT:
            break
    else:
        raise SystemExit(cid + ': still over the limit at the coarsest spacing')
    for v, b in zip(out_v, blobs):
        assert np.array_equal(decode(gzip.decompress(b), v.shape), v), 'the coding does not return the volume'
    nz, ny, nx = out_v[0].shape
    info = lambda b: dict(sha=hashlib.sha256(b).hexdigest(), bytes=len(b))
    out = dict(meta, id=cid, mod='mr', who=src['who'], changes=CHANGES, source=dict(name=src['name'], url=src['url'], lic=src['lic'], licUrl=src['licUrl']),
               nx=nx, ny=ny, nz=nz, sp=[round(sp2[2], 4), round(sp2[1], 4), round(sp2[0], 4)], seq=seqs[0][1], win=window_of(out_v[0]), vol=info(blobs[0]))
    if len(seqs) > 1:
        out['more'] = [dict(k=k, n=n, win=window_of(v), **info(b)) for (k, n, _), v, b in list(zip(seqs, out_v, blobs))[1:]]
    l2 = None
    if lab is not None:
        l2, _ = at_spacing(lab, base, new, 0)
        l2 = l2.astype(np.uint8)
        assert l2.shape == out_v[0].shape, 'outlines and scan differ: %r %r' % (l2.shape, out_v[0].shape)
        present = [int(i) for i in np.unique(l2) if i]
        lblob = gz(l2.tobytes())
        out['lab'] = info(lblob)
        out['names'] = [dict(i=i, name=names[i], color=colour(i), at=spot(l2 == i), **({'finding': True} if i in finding_labels else {})) for i in present]
        hit = np.isin(l2, list(finding_labels))
        assert not finding_labels or hit.any(), cid + ': the finding is not in the packed volume'
        if finding_labels:
            out['focus'] = spot(hit)
    focus = out.get('focus') or [nx // 2, ny // 2, nz // 2]
    at = (focus[2], focus[1], focus[0])
    os.makedirs(os.path.join(OUT, 'check'), exist_ok=True)
    rows = [views(v, sp2, at, out['win'] if i == 0 else out['more'][i - 1]['win'], l2 if i == 0 else None, finding_labels) for i, v in enumerate(out_v)]
    sheet = Image.new('RGB', (max(sum(p.width for p in r) + 16 for r in rows), sum(max(p.height for p in r) + 8 for r in rows)), (40, 0, 60))
    y = 0
    for r in rows:
        x = 0
        for p in r:
            sheet.paste(p, (x, y))
            x += p.width + 8
        y += max(p.height for p in r) + 8
    sheet.save(os.path.join(OUT, 'check', cid + '.png'))
    first = meta.get('planes', ['axial'])[0]
    thumb = views(out_v[0], sp2, at, out['win'])[['axial', 'coronal', 'sagittal'].index(first)]
    side = max(thumb.size)
    square = Image.new('RGB', (side, side), (0, 0, 0))
    square.paste(thumb, ((side - thumb.width) // 2, (side - thumb.height) // 2))
    square.resize((192, 192), Image.LANCZOS).save(os.path.join(OUT, cid + '.jpg'), quality=82, optimize=True)
    open(os.path.join(OUT, cid + '.vol.gz'), 'wb').write(blobs[0])
    for (k, _, _), b in list(zip(seqs, blobs))[1:]:
        open(os.path.join(OUT, cid + '.' + k + '.vol.gz'), 'wb').write(b)
    if l2 is not None:
        open(os.path.join(OUT, cid + '.lab.gz'), 'wb').write(lblob)
    json.dump(out, open(os.path.join(OUT, cid + '.json'), 'w'), indent=1)
    say('packed', cid, nx, ny, nz, out['sp'], 'win', out['win'])


# ---------------------------------------------------------------- the sources
def src_glioma(want=5):
    """brain tumour: four sequences of one head on one grid, outlines approved by neuroradiologists"""
    import SimpleITK as sitk
    path = 'datasets/msd-brain-mri/Task01_BrainTumour.tar'
    got, ids, listed, chans = collections.defaultdict(dict), [], None, None
    with tarfile.open(fileobj=io.BufferedReader(Stream(path), 1 << 22), mode='r|*') as t:
        for m in t:
            if m.isfile() and re.search(r'(^|/)dataset\.json$', m.name) and '/._' not in m.name:
                d = json.load(t.extractfile(m))
                listed, chans = d.get('labels'), d.get('modality')
                say('the set\'s own labels:', listed, 'channels:', chans)
                continue
            mm = re.search(r'/(imagesTr|labelsTr)/(?!\._)(BRATS_\d+)\.nii\.gz$', m.name)
            if not mm or not m.isfile():
                continue
            kind, cid = mm.groups()
            if cid not in ids:
                if len(ids) >= 16:
                    continue
                ids.append(cid)
            p = os.path.join(WORK, cid + '.' + kind + '.nii.gz')
            with open(p, 'wb') as f:
                f.write(t.extractfile(m).read())
            got[cid][kind] = p
            if len(ids) >= 16 and all(len(got[i]) == 2 for i in ids):
                break
    # what each channel and number means must be what we say it means
    names = [chans[str(i)].lower() for i in range(4)]
    assert names[0] == 'flair' and names[1] == 't1w' and names[2] in ('t1gd', 't1gd ') and names[3] == 't2w', 'unexpected channels: %r' % chans
    assert re.search('edema', listed['1'], re.I) and re.search('non', listed['2'], re.I) and re.search('enhancing', listed['3'], re.I), 'unexpected labels: %r' % listed
    sized = []
    for i in ids:
        if len(got[i]) != 2:
            continue
        lab, sp = turned(read(got[i]['labelsTr']))
        bright = float((lab == 3).sum()) * sp[0] * sp[1] * sp[2]
        say(i, 'enhancing tumour %.1f ml' % (bright / 1000))
        if bright >= 3000:
            sized.append((bright, i))
    sized.sort(reverse=True)
    assert len(sized) >= want, 'too few clear tumours'
    for n, (_, i) in enumerate(sized[1:1 + want], 1):   # clear, but not the most distorted one
        img = read(got[i]['imagesTr'])
        parts = [turned(img[:, :, :, k]) for k in range(4)]
        sp = parts[0][1]
        lab, _ = turned(read(got[i]['labelsTr']))
        seqs = [('t1c', 'T1 with contrast', parts[2][0]), ('flair', 'FLAIR', parts[0][0]), ('t1', 'T1', parts[1][0]), ('t2', 'T2', parts[3][0])]
        pack('mr-head-glioma-%d' % n, seqs, sp, dict(region='head', h=False, finding='glioma', title='Glioma (brain tumour)', src='glioma', case=i, planes=['axial', 'coronal', 'sagittal']),
             lab.astype(np.uint8), {1: 'Swelling around the tumour (oedema)', 2: 'Tumour, non-enhancing core', 3: 'Tumour, enhancing part'}, [1, 2, 3])


# which graded column makes each case, and how it is worded
SPINE = [('herniation', 'disc-herniation', 'Disc herniation', 2), ('listhesis', 'listhesis', 'Spondylolisthesis', 1), ('modic', 'disc-degeneration', 'Worn disc with bone changes', 1)]
LEVEL = {1: 'lowest lumbar disc', 2: 'second disc from the bottom', 3: 'third disc from the bottom', 4: 'fourth disc from the bottom'}


def spine_picks(rows):
    """the candidates for each kind, best first: one finding at one level, so the title is the whole story of what was graded as abnormal in that column"""
    by = collections.defaultdict(list)
    for r in rows:
        by[r['Patient']].append({k: int(float(v or 0)) for k, v in r.items() if k != 'Patient'})
    out = []
    for kind, finding, title, want in SPINE:
        cand = []
        for p, levels in by.items():
            h = [x for x in levels if x['Disc herniation']]
            s = [x for x in levels if x['Spondylolisthesis']]
            m = [x for x in levels if x['Modic'] and x['Disc narrowing']]
            hit = h if kind == 'herniation' else s if kind == 'listhesis' else m
            if len(hit) != 1 or hit[0]['IVD label'] not in LEVEL:
                continue
            if (kind != 'herniation' and h) or (kind != 'listhesis' and s):   # nothing else a title would leave out
                continue
            others = sum(1 for x in levels if x is not hit[0] and (x['Modic'] or x['Disc narrowing'] or x['Pfirrman grade'] >= 4))
            cand.append((others, hit[0]['IVD label'], int(p), p, hit[0]))
        cand.sort()
        out.extend((p, finding, '%s, %s' % (title, LEVEL[level]), x, want) for others, level, _, p, x in cand)
    return out


def saturated(image):
    """some of the source's own files are clipped: a large part of the body sits at the top value, and no window brings it back"""
    import SimpleITK as sitk
    a = sitk.GetArrayViewFromImage(image)
    b = a[a > 0]
    return not b.size or float((b >= b.max()).mean()) > 0.02


def src_spine():
    """lumbar spine: sagittal T2 with T1 on its grid. No outlines: the set's outlines were not all checked by a radiologist."""
    url = 'https://huggingface.co/datasets/%s/resolve/main/datasets/spider-spine-mri/' % SRC_REPO
    head = dict(UA, Authorization='Bearer ' + TOKEN) if TOKEN else UA
    text = fetch(url + 'radiological_gradings.csv', head).read().decode('utf-8-sig')
    rows = list(csv.DictReader(io.StringIO(text)))
    assert {'Patient', 'IVD label', 'Modic', 'Spondylolisthesis', 'Disc herniation', 'Disc narrowing', 'Pfirrman grade'} <= set(rows[0]), 'the gradings changed: %r' % list(rows[0])
    z = rzip('datasets/spider-spine-mri/images.zip')
    have = set(z.namelist())
    name = lambda p, s: next((n for n in have if n.endswith('/%s_%s.mha' % (p, s)) or n == '%s_%s.mha' % (p, s)), None)
    count, used, wanted = collections.Counter(), set(), {}
    for p, finding, title, x, want in spine_picks([r for r in rows if name(r['Patient'], 't1') and name(r['Patient'], 't2')]):
        wanted[finding] = want
        if p in used or count[finding] >= want:
            continue
        t2, own1 = read(z.read(name(p, 't2')), 't2.mha'), read(z.read(name(p, 't1')), 't1.mha')
        if saturated(t2) or saturated(own1):
            say(p, 'passed over: the source image is saturated')
            continue
        used.add(p)
        t1 = onto(own1, t2)
        a2, sp = turned(t2)
        a1, _ = turned(t1)
        count[finding] += 1
        say(p, title, x)
        pack('mr-spine-%s-%d' % (finding, count[finding]), [('t2', 'T2', a2), ('t1', 'T1', a1)], sp,
             dict(region='spine', h=False, finding=finding, title=title, src='spine', case='patient %s' % p, planes=['sagittal']))   # taken as thick side slices: other planes rebuilt from them cannot be read
    assert len(wanted) == len(SPINE) and all(count[f] == n for f, n in wanted.items()), 'too few clear cases: %r' % dict(count)


def src_hcc(want=4):
    """liver cancer: the arterial phase with pre-contrast, portal venous and delayed on its grid; outlines by radiologist 1"""
    z = rzip('datasets/liverhccseg-mri/nifti_and_segms.zip')
    files = collections.defaultdict(dict)
    for n in z.namelist():
        if n.endswith('.nii.gz') and '__MACOSX' not in n:
            files[n.split('/')[1]][n.split('/')[-1]] = n
    sized = []
    for p, f in sorted(files.items()):
        if not all(k in f for k in ('art.nii.gz', 'art_pre.nii.gz', 'art_pv.nii.gz', 'art_del.nii.gz', 'rater1_liver.nii.gz')):
            continue
        tumours = sorted(k for k in f if re.match(r'rater1_tumor\d*\.nii\.gz$', k))
        if len(tumours) != 1:
            continue
        m, sp = turned(read(z.read(f[tumours[0]])))
        ml = float((m > 0).sum()) * sp[0] * sp[1] * sp[2] / 1000
        say(p, 'tumour %.0f ml' % ml)
        if ml >= 8:
            sized.append((ml, p, tumours[0]))
    sized.sort(reverse=True)
    picks = sized[1:1 + want]
    assert len(picks) == want, 'too few clear cases'
    for n, (_, p, tfile) in enumerate(picks, 1):
        f = files[p]
        art = read(z.read(f['art.nii.gz']))
        seqs = []
        # art_pre, art_pv and art_del are the source's own copies of the other phases, already moved onto the arterial one
        for k, label, fn in (('art', 'Arterial', 'art.nii.gz'), ('pre', 'Before contrast', 'art_pre.nii.gz'), ('pv', 'Portal venous', 'art_pv.nii.gz'), ('del', 'Delayed', 'art_del.nii.gz')):
            img = art if k == 'art' else onto(read(z.read(f[fn])), art)
            a, sp = turned(img)
            seqs.append((k, label, a))
        liver, _ = turned(onto(read(z.read(f['rater1_liver.nii.gz'])), art, nearest=True))
        tum, _ = turned(onto(read(z.read(f[tfile])), art, nearest=True))
        lab = (liver > 0).astype(np.uint8)
        lab[tum > 0] = 2
        pack('mr-abdomen-hcc-%d' % n, seqs, turned(art)[1], dict(region='abdomen', h=False, finding='liver-cancer', title='Hepatocellular carcinoma', src='hcc', case=p, planes=['axial', 'coronal', 'sagittal'], contrast=True),
             lab, {1: 'Liver', 2: 'Liver tumour'}, [2])


def upload():
    files = [f for f in sorted(os.listdir(OUT)) if os.path.isfile(os.path.join(OUT, f))]
    say('files', len(files))
    if DRY or not files:
        return
    api = HfApi(token=TOKEN)
    ops = [CommitOperationAdd(path_in_repo=OUT_DIR + '/' + f, path_or_fileobj=os.path.join(OUT, f)) for f in files]
    for i in range(8):
        try:
            api.create_commit(OUT_REPO, ops, repo_type='dataset', commit_message='MRI cases: ' + os.environ['KEY'])
            break
        except Exception as e:
            say('commit retry', i + 1, repr(e)[:200])
            time.sleep(60 * (i + 1))
    else:
        raise SystemExit('could not commit')
    have = {x.path: x for x in api.list_repo_tree(OUT_REPO, OUT_DIR, repo_type='dataset')}
    for f in files:
        x = have.get(OUT_DIR + '/' + f)
        assert x and x.size == os.path.getsize(os.path.join(OUT, f)), 'missing or wrong size after upload: ' + f
    say('uploaded and checked', len(files))


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    {'glioma': src_glioma, 'spine': src_spine, 'hcc': src_hcc}[os.environ['KEY']]()
    upload()
