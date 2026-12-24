"""Packs medically checked CT cases into the open dataset the site serves (scans/ct/).

One source per run (env KEY). Env: HF_TOKEN; DRY=1 writes the files locally and uploads only the check pictures' artifact.
Per case it writes:
  <id>.vol.gz   int16 Hounsfield values clipped to -1024..3071, [z][y][x], differences along z then x, zigzag coded,
                all low bytes then all high bytes, gzip. z 0 is nearest the head, y 0 is the front, x 0 is the patient's right.
  <id>.lab.gz   one byte per voxel (0 = nothing), gzip, when the source names organs or outlines the finding.
  <id>.json     sizes, spacing, fingerprints, names, where the finding is, licence and who checked.
  <id>.jpg      the preview.
  check/<id>.png  three planes side by side, to look at before the case is published.
Only voxels outside the patient are flattened to air. A volume is kept at the finest spacing that gives under 15 MB.
Sources whose licence allows redistribution only; the source and who checked it are recorded in every case file.
"""
import collections, gzip, hashlib, io, json, os, re, sys, tarfile, time, urllib.request, zipfile
import numpy as np
from scipy import ndimage
from PIL import Image
from huggingface_hub import CommitOperationAdd, HfApi

SRC_REPO = 'Middle-child/moby-public-assets'
OUT_REPO = 'Middle-child/moby-site-files'
OUT_DIR = 'scans/ct'
LIMIT = 15_000_000
TOKEN = os.environ.get('HF_TOKEN', '')
DRY = os.environ.get('DRY') == '1'
WORK = os.environ.get('WORK', 'work')
OUT = os.path.join(WORK, 'out')
UA = {'User-Agent': 'research-fetch'}


def say(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- reading the sources

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def locate(path):
    """the address the file is really served from (the key never goes to that second host)"""
    url = 'https://huggingface.co/datasets/%s/resolve/main/%s' % (SRC_REPO, path)
    head = dict(UA, Authorization='Bearer ' + TOKEN) if TOKEN else dict(UA)
    opener = urllib.request.build_opener(_NoRedirect)
    for i in range(6):
        try:
            opener.open(urllib.request.Request(url, headers=dict(head, Range='bytes=0-0')), timeout=90)
            return url, head
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308):
                loc = urllib.parse.urljoin(url, e.headers['Location'])
                if urllib.parse.urlparse(loc).hostname == 'huggingface.co':
                    url = loc
                    continue
                return loc, dict(UA)
            err = e
        except Exception as e:
            err = e
        time.sleep(5 * (i + 1))
    raise SystemExit('cannot reach %s: %s' % (path, err))


def fetch(url, head, extra=None):
    for i in range(8):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=dict(head, **(extra or {}))), timeout=180)
        except Exception as e:
            err = e
            time.sleep(10 * (i + 1))
    raise SystemExit('read failed: %s' % err)


class Ranged(io.RawIOBase):
    """a remote file read by byte ranges, so one entry of a large archive costs only its own bytes"""

    def __init__(self, path):
        self.path = path
        self._where()
        self.p = 0

    def _where(self):
        self.url, self.head = locate(self.path)
        self.at = time.time()
        r = fetch(self.url, self.head, {'Range': 'bytes=0-0'})
        self.n = int(r.headers['Content-Range'].split('/')[1])

    def seek(self, o, w=0):
        self.p = {0: o, 1: self.p + o, 2: self.n + o}[w]
        return self.p

    def tell(self):
        return self.p

    def seekable(self):
        return True

    def readable(self):
        return True

    def readinto(self, b):
        if self.p >= self.n:
            return 0
        if time.time() - self.at > 1800:   # a signed address does not last
            self._where()
        end = min(self.n, self.p + len(b)) - 1
        for i in range(5):
            d = fetch(self.url, self.head, {'Range': 'bytes=%d-%d' % (self.p, end)}).read()
            if len(d) == end - self.p + 1:
                break
            time.sleep(3 * (i + 1))
        else:
            raise SystemExit('short read in ' + self.path)
        b[:len(d)] = d
        self.p += len(d)
        return len(d)


def rzip(path):
    return zipfile.ZipFile(io.BufferedReader(Ranged(path), 1 << 20))


def hf_list(folder):
    url = 'https://huggingface.co/api/datasets/%s/tree/main/%s?recursive=true' % (SRC_REPO, folder)
    head = dict(UA, Authorization='Bearer ' + TOKEN) if TOKEN else UA
    return [x['path'] for x in json.load(fetch(url, head)) if x['type'] == 'file']


# ---------------------------------------------------------------- one packed case

def body_mask(hu):
    """the patient: the largest connected thing denser than fat-air, filled slice by slice; the table and the room are left out"""
    small = hu[:, ::2, ::2] > -500
    lab, n = ndimage.label(small)
    if n > 1:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        small = np.isin(lab, np.flatnonzero(sizes > 0.05 * sizes.max()))
    for z in range(small.shape[0]):
        small[z] = ndimage.binary_fill_holes(small[z])
    small = ndimage.binary_dilation(small, iterations=3)
    up = np.repeat(np.repeat(small, 2, axis=1), 2, axis=2)
    return up[:, :hu.shape[1], :hu.shape[2]]


def code(hu):
    d = np.diff(hu, axis=0, prepend=np.zeros((1,) + hu.shape[1:], np.int16))
    d = np.diff(d, axis=2, prepend=np.zeros(hu.shape[:2] + (1,), np.int16))
    u = ((d.astype(np.int32) << 1) ^ (d.astype(np.int32) >> 31)).astype(np.uint16)
    return (u & 255).astype(np.uint8).tobytes() + (u >> 8).astype(np.uint8).tobytes()


def decode(raw, shape):
    n = shape[0] * shape[1] * shape[2]
    b = np.frombuffer(raw, np.uint8)
    u = (b[:n].astype(np.uint16) | (b[n:].astype(np.uint16) << 8)).astype(np.int32)
    d = ((u >> 1) ^ -(u & 1)).astype(np.int16).reshape(shape)
    return np.cumsum(np.cumsum(d, axis=2, dtype=np.int16), axis=0, dtype=np.int16)


def at_spacing(a, sp, new, order):
    f = [s / t for s, t in zip(sp, new)]
    if all(abs(x - 1) < 0.02 for x in f):
        return a, sp
    out = ndimage.zoom(a, f, order=order, mode='nearest', grid_mode=True, prefilter=False)
    return out, tuple(sp[i] * a.shape[i] / out.shape[i] for i in range(3))


def gz(b):
    return gzip.compress(b, 9, mtime=0)


def window(a, level, width):
    return (np.clip((a.astype(np.float32) - level + width / 2) / width, 0, 1) * 255).astype(np.uint8)


def views(hu, sp, at, win, lab=None, marks=()):
    """axial, coronal and sagittal through one point, at true proportions, the marked labels tinted"""
    z, y, x = at
    planes = [(hu[z], None if lab is None else lab[z], sp[1], sp[2]),
              (hu[:, y], None if lab is None else lab[:, y], sp[0], sp[2]),
              (hu[:, :, x], None if lab is None else lab[:, :, x], sp[0], sp[1])]
    out = []
    for img, m, sr, sc in planes:
        rgb = np.stack([window(img, *win)] * 3, axis=2)
        if m is not None and marks:
            hit = np.isin(m, list(marks))
            rgb[hit] = (rgb[hit] * 0.5 + np.array([255, 70, 60]) * 0.5).astype(np.uint8)
        h, w = img.shape
        out.append(Image.fromarray(rgb).resize((max(1, round(w * sc / min(sr, sc))), max(1, round(h * sr / min(sr, sc)))), Image.BILINEAR))
    return out


def colour(i):
    h = (i * 0.61803398875) % 1.0
    import colorsys
    r, g, b = colorsys.hsv_to_rgb(h, 0.62, 1.0)
    return '#%02x%02x%02x' % (int(r * 255), int(g * 255), int(b * 255))


def pack(cid, hu, sp, meta, lab=None, names=None, finding_labels=(), check_only=False):
    """hu [z][y][x] int16, sp (dz, dy, dx) in mm, already turned head first, front first, patient's right first"""
    hu = np.clip(hu, -1024, 3071).astype(np.int16)
    assert hu.ndim == 3 and min(hu.shape) >= 8, 'not a volume: %r' % (hu.shape,)
    body = body_mask(hu)
    hu = np.where(body, hu, np.int16(-1024))
    zz, yy, xx = [np.flatnonzero(body.any(axis=a)) for a in ((1, 2), (0, 2), (0, 1))]
    cut = tuple(slice(max(0, v[0] - 3), min(hu.shape[i], v[-1] + 4)) for i, v in enumerate((zz, yy, xx)))
    hu = hu[cut]
    if lab is not None:
        lab = lab[cut]
    base_sp = tuple(float(s) for s in sp)
    for s in (0, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.5, 1.7, 2.0, 2.4):
        new = tuple(max(b, s) for b in base_sp)
        h2, sp2 = at_spacing(hu, base_sp, new, 1)
        h2 = h2.astype(np.int16)
        if h2.size > 90_000_000:
            continue
        blob = gz(code(h2))
        say('  spacing', [round(v, 2) for v in sp2], 'shape', h2.shape, '%.1f MB' % (len(blob) / 1e6))
        if len(blob) <= LIMIT:
            break
    else:
        raise SystemExit(cid + ': still over the limit at the coarsest spacing')
    assert np.array_equal(decode(gzip.decompress(blob), h2.shape), h2), 'the coding does not return the volume'
    out = dict(meta, id=cid, nx=h2.shape[2], ny=h2.shape[1], nz=h2.shape[0], sp=[round(sp2[2], 4), round(sp2[1], 4), round(sp2[0], 4)],
               vol=dict(sha=hashlib.sha256(blob).hexdigest(), bytes=len(blob)))
    l2 = None
    if lab is not None:
        l2, _ = at_spacing(lab, base_sp, new, 0)
        l2 = l2.astype(np.uint8)
        assert l2.shape == h2.shape, 'organ map and scan differ: %r %r' % (l2.shape, h2.shape)
        present = [int(i) for i in np.unique(l2) if i]
        lblob = gz(l2.tobytes())
        where = {}
        for i in present:
            com = ndimage.center_of_mass(l2 == i)
            where[i] = [int(round(com[2])), int(round(com[1])), int(round(com[0]))]
        out['lab'] = dict(sha=hashlib.sha256(lblob).hexdigest(), bytes=len(lblob))
        out['names'] = [dict(i=i, name=names[i], color=colour(i), at=where[i], **({'finding': True} if i in finding_labels else {})) for i in present]
        hit = np.isin(l2, list(finding_labels))
        if finding_labels and hit.any():
            z = int(hit.sum(axis=(1, 2)).argmax())
            cy, cx = ndimage.center_of_mass(hit[z])
            out['focus'] = [int(round(cx)), int(round(cy)), z]
        elif finding_labels:
            raise SystemExit(cid + ': the finding is not in the packed volume')
    focus = out.get('focus') or [h2.shape[2] // 2, h2.shape[1] // 2, h2.shape[0] // 2]
    win = meta['win']
    os.makedirs(os.path.join(OUT, 'check'), exist_ok=True)
    pics = views(h2, sp2, (focus[2], focus[1], focus[0]), win, l2, finding_labels)
    sheet = Image.new('RGB', (sum(p.width for p in pics) + 16, max(p.height for p in pics)), (40, 0, 60))
    x = 0
    for p in pics:
        sheet.paste(p, (x, 0))
        x += p.width + 8
    sheet.save(os.path.join(OUT, 'check', cid + '.png'))
    thumb = views(h2, sp2, (focus[2], focus[1], focus[0]), win)[0]
    side = max(thumb.size)
    square = Image.new('RGB', (side, side), (0, 0, 0))
    square.paste(thumb, ((side - thumb.width) // 2, (side - thumb.height) // 2))
    square.resize((192, 192), Image.LANCZOS).save(os.path.join(OUT, cid + '.jpg'), quality=82, optimize=True)
    open(os.path.join(OUT, cid + '.vol.gz'), 'wb').write(blob)
    if l2 is not None:
        open(os.path.join(OUT, cid + '.lab.gz'), 'wb').write(lblob)
    json.dump(out, open(os.path.join(OUT, cid + '.json'), 'w'), indent=1)
    say('packed', cid, out['nx'], out['ny'], out['nz'], out['sp'], '%.1f MB' % (len(blob) / 1e6))


def turned_nifti(path_or_bytes, mask=False):
    """a NIfTI volume turned to [z][y][x] with head first, front first, patient's right first"""
    import nibabel as nib
    if isinstance(path_or_bytes, bytes):
        fh = nib.Nifti1Image.from_bytes(gzip.decompress(path_or_bytes) if path_or_bytes[:2] == b'\x1f\x8b' else path_or_bytes)
        img = nib.as_closest_canonical(fh)
    else:
        img = nib.as_closest_canonical(nib.load(path_or_bytes))
    a = np.asanyarray(img.dataobj)
    a = a[::-1, ::-1, ::-1].transpose(2, 1, 0)
    sx, sy, sz = [float(v) for v in img.header.get_zooms()[:3]]
    a = np.ascontiguousarray(a)
    return (a.astype(np.uint8) if mask else np.rint(a).astype(np.int16)), (sz, sy, sx)


# ---------------------------------------------------------------- the sources

WIN = dict(brain=[40, 80], stroke=[35, 40], lung=[-600, 1500], soft=[50, 400], media=[50, 350], liver=[80, 160], bone=[400, 1800])

TS_PICK = [   # id, region, study types, window, title
    ('ct-head-normal-1', 'head', ['ct angiography head'], 'brain', 'Head, with contrast in the arteries'),
    ('ct-neck-normal-1', 'neck', ['ct neck'], 'soft', 'Neck'),
    ('ct-chest-normal-1', 'chest', ['ct thorax-chest', 'ct thorax'], 'lung', 'Chest'),
    ('ct-heart-normal-1', 'heart', ['ct heart', 'ct heart-thorakale aorta'], 'media', 'Heart and great vessels'),
    ('ct-abdomen-normal-1', 'abdomen', ['ct abdomen-pelvis'], 'soft', 'Abdomen and pelvis'),
    ('ct-spine-normal-1', 'spine', ['ct spine'], 'bone', 'Spine'),
    ('ct-pelvis-normal-1', 'pelvis', ['ct pelvis'], 'soft', 'Pelvis'),
    ('ct-leg-normal-1', 'leg', ['ct angiography pelvis-leg', 'ct angiography neck-thx-abd-pelvis-leg'], 'soft', 'Pelvis and legs, with contrast'),
]


def ts_name(f):
    n = f.replace('_', ' ')
    m = re.match(r'(.*) (left|right)$', n)
    if m:
        n = m.group(2) + ' ' + m.group(1)
    n = re.sub(r'^vertebrae ([CTLS]\d+)$', r'\1 vertebra', n)
    return n[:1].upper() + n[1:]


def src_ts():
    import csv
    z = rzip('datasets/totalsegmentator-v2.0.1/Totalsegmentator_dataset_v201.zip')
    info = {i.filename: i for i in z.infolist()}
    rows = list(csv.DictReader(io.StringIO(z.read('meta.csv').decode('utf-8-sig')), delimiter=';'))
    healthy = [r for r in rows if r['pathology'] == 'no_pathology' and r['image_id'] + '/ct.nii.gz' in info]
    say('healthy cases:', len(healthy))
    used = set()
    for cid, region, kinds, win, title in TS_PICK:
        c = [r for r in healthy if r['study_type'].strip() in kinds and r['image_id'] not in used]
        grown = [r for r in c if 18 <= float(r['age'] or 0) <= 65] or c
        if not grown:
            say('no healthy case for', region)
            continue
        grown.sort(key=lambda r: -info[r['image_id'] + '/ct.nii.gz'].file_size)
        r = grown[min(1, len(grown) - 1)]   # the second largest: full cover without the oddest one
        sid = r['image_id']
        used.add(sid)
        say(cid, '<-', sid, r['study_type'], r['age'], r['gender'])
        hu, sp = turned_nifti(z.read(sid + '/ct.nii.gz'))
        segs = sorted(n for n in info if n.startswith(sid + '/segmentations/') and n.endswith('.nii.gz'))
        lab = np.zeros(hu.shape, np.uint8)
        names, k = {}, 0
        for s in segs:
            m, _ = turned_nifti(z.read(s), mask=True)
            if m.shape != hu.shape or not m.any():
                continue
            k += 1
            lab[m > 0] = k
            names[k] = ts_name(s.rsplit('/', 1)[1][:-7])
        assert k >= 3, 'organs missing for ' + sid
        pack(cid, hu, sp, dict(region=region, h=True, title=title, src='totalseg', case=sid, win=WIN[win], age=int(float(r['age'] or 0)), sex=r['gender'].upper(), contrast='angiography' in r['study_type']), lab, names)


MSD = {
    'msd-lung': ('datasets/msd-lung/Task06_Lung.tar', 'chest', 'lung-cancer', 'lung', {1: 'Lung cancer'}, [1], 'Lung cancer', 2),
    'msd-liver': ('datasets/msd-liver/Task03_Liver.tar', 'abdomen', 'liver-tumour', 'liver', {1: 'Liver', 2: 'Liver tumour'}, [2], 'Liver tumour', 1),
    'msd-pancreas': ('datasets/msd-pancreas/Task07_Pancreas.tar', 'abdomen', 'pancreas-tumour', 'soft', {1: 'Pancreas', 2: 'Pancreatic tumour'}, [2], 'Pancreatic tumour', 1),
    'msd-colon': ('datasets/msd-colon/Task10_Colon.tar', 'abdomen', 'colon-cancer', 'soft', {1: 'Colon cancer'}, [1], 'Colon cancer', 1),
}


def src_msd(key):
    path, region, finding, win, names, marks, title, want = MSD[key]
    url, head = locate(path)
    got = collections.defaultdict(dict)
    ids = []
    with tarfile.open(fileobj=fetch(url, head), mode='r|*') as t:
        for m in t:
            mm = re.search(r'/(imagesTr|labelsTr)/(?!\._)([A-Za-z]+_\d+)\.nii\.gz$', m.name)
            if not mm or not m.isfile():
                continue
            kind, cid = mm.groups()
            if cid not in ids:
                if len(ids) >= 10:
                    continue
                ids.append(cid)
            p = os.path.join(WORK, cid + '.' + kind + '.nii.gz')
            with open(p, 'wb') as f:
                f.write(t.extractfile(m).read())
            got[cid][kind] = p
            if len(ids) >= 10 and all(len(got[i]) == 2 for i in ids):
                break
    full = [i for i in ids if len(got[i]) == 2]
    say(key, 'candidates', full)
    assert full, 'no complete case in ' + path
    sized = []
    for i in full:
        m, sp = turned_nifti(got[i]['labelsTr'], mask=True)
        sized.append((float(np.isin(m, marks).sum() * sp[0] * sp[1] * sp[2]), i))
    sized.sort(reverse=True)
    picks = [i for v, i in sized[1:1 + want]] or [sized[0][1]]   # clear, but not the most distorted one
    for n, i in enumerate(picks, 1):
        hu, sp = turned_nifti(got[i]['imagesTr'])
        lab, _ = turned_nifti(got[i]['labelsTr'], mask=True)
        pack('ct-%s-%s-%d' % (region, finding, n), hu, sp, dict(region=region, h=False, finding=finding, title=title, src=key, case=i, win=WIN[win], contrast=region == 'abdomen'), lab, names, marks)


def dcm_series(files):
    """slices of one series -> volume turned our way, spacing, and what is needed to place outlines on it"""
    import pydicom
    ds = [pydicom.dcmread(io.BytesIO(b)) for b in files]
    ds = [d for d in ds if hasattr(d, 'ImagePositionPatient') and hasattr(d, 'PixelData')]
    ori = np.array([float(v) for v in ds[0].ImageOrientationPatient])
    assert np.allclose(np.abs(ori), [1, 0, 0, 0, 1, 0], atol=0.02), 'a tilted or unusual series: %r' % ori
    ds.sort(key=lambda d: -float(d.ImagePositionPatient[2]))   # head first
    zs = np.array([float(d.ImagePositionPatient[2]) for d in ds])
    step = np.median(np.abs(np.diff(zs)))
    assert step > 0 and np.all(np.abs(np.abs(np.diff(zs)) - step) < 0.35 * step + 0.2), 'uneven slices'
    hu = np.stack([(d.pixel_array.astype(np.float32) * float(getattr(d, 'RescaleSlope', 1)) + float(getattr(d, 'RescaleIntercept', 0))) for d in ds])
    hu = np.rint(np.clip(hu, -1024, 3071)).astype(np.int16)
    if ori[0] < 0:
        hu = hu[:, :, ::-1]
    if ori[4] < 0:
        hu = hu[:, ::-1, :]
    ps = [float(v) for v in ds[0].PixelSpacing]
    origin = np.array([float(v) for v in ds[0].ImagePositionPatient])
    geo = dict(zs=zs, origin=origin, ps=ps, ori=ori, shape=hu.shape, uids=[str(d.SOPInstanceUID) for d in ds])
    return np.ascontiguousarray(hu), (float(step), ps[0], ps[1]), geo


def src_kidney():
    import csv
    z = rzip('datasets/kidneyct-id/kidneyct-id.zip')
    names = z.namelist()
    rows = list(csv.DictReader(io.StringIO(z.read([n for n in names if n.endswith('.csv')][0]).decode('utf-8-sig'))))
    for kind, finding, title, win in (('stone', 'kidney-stone', 'Kidney stone', 'soft'), ('tumor', 'kidney-tumour', 'Kidney tumour', 'soft')):
        c = [r for r in rows if r['class'].strip().lower().startswith(kind[:4]) and r['contrast'] == ('no' if kind == 'stone' else 'yes') and r['case_id'] + '.npz' in names]
        c = c or [r for r in rows if r['class'].strip().lower().startswith(kind[:4]) and r['case_id'] + '.npz' in names]
        assert c, 'no %s case' % kind
        r = c[0]
        d = np.load(io.BytesIO(z.read(r['case_id'] + '.npz')), allow_pickle=False)
        hu = d['hu'].astype(np.int16)
        sx, sy, sz = [float(v) for v in np.broadcast_to(d['spacing_xyz'], (3,))]
        say(r['case_id'], r['class'], hu.shape, (sx, sy, sz), 'config', str(d['config'])[:600])
        flip = os.environ.get('KIDNEY_FLIP', 'z')
        for ax, ch in enumerate('zyx'):
            if ch in flip:
                hu = np.flip(hu, axis=ax)
        pack('ct-abdomen-%s-1' % finding, np.ascontiguousarray(hu), (sz, sy, sx), dict(region='abdomen', h=False, finding=finding, title=title, src='kidneyct', case=r['case_id'], win=WIN[win], age=int(r['age']), sex=r['sex'], contrast=r['contrast'] == 'yes'))


def src_stroke():
    import csv
    z = rzip('datasets/cpaisd-stroke/dataset.zip')
    names = z.namelist()
    rows = list(csv.DictReader(io.StringIO(z.read('dataset/summary.csv').decode('utf-8-sig'))))
    studies = collections.defaultdict(list)
    for n in names:
        m = re.match(r'dataset/(train|val|test)/([^/]+)/(\d+)/raw\.dcm$', n)
        if m:
            studies[m.group(2)].append((int(m.group(3)), n[:-7]))
    best = None
    pool = [r for r in rows if r['name'] in studies and r['dsa'] == 'True' and r['lethality'] == 'False'] or [r for r in rows if r['name'] in studies]
    for r in pool[:14]:
        area = 0
        for _, base in studies[r['name']]:
            m = np.load(io.BytesIO(z.read(base + 'mask.npz')), allow_pickle=False)
            area += int((m[m.files[0]] == 1).sum())
        say('study', r['name'][-12:], 'core pixels', area, 'age', r['age'], r['sex'], 'nihss', r['nihss'])
        if 2000 < area and (best is None or area > best[0]) and area < 120000:
            best = (area, r)
    assert best, 'no study with a clear core'
    r = best[1]
    slices = studies[r['name']]
    blobs = [z.read(base + 'raw.dcm') for _, base in slices]
    masks = [np.load(io.BytesIO(z.read(base + 'mask.npz')), allow_pickle=False) for _, base in slices]
    import pydicom
    uid_mask = {str(pydicom.dcmread(io.BytesIO(b), stop_before_pixels=True).SOPInstanceUID): m[m.files[0]] for b, m in zip(blobs, masks)}
    hu, sp, geo = dcm_series(blobs)
    lab = np.stack([uid_mask[u] for u in geo['uids']]).astype(np.uint8)
    assert lab.shape == hu.shape and set(np.unique(lab)) <= {0, 1, 2}, 'mask does not fit: %r %r' % (lab.shape, np.unique(lab))
    pack('ct-head-stroke-1', hu, sp, dict(region='head', h=False, finding='stroke', title='Early ischaemic stroke', src='cpaisd', case=r['name'][-12:], win=WIN['stroke'], age=int(r['age']), sex=r['sex'], contrast=False), lab, {1: 'Infarct core', 2: 'Penumbra'}, [1])


def tcia_series(folder):
    """the parts of one TCIA collection -> {patient: {series folder: [entry names]}} with the open archive of each"""
    out = collections.defaultdict(dict)
    part = sorted(p for p in hf_list(folder) if p.endswith('.zip'))[0]   # one part holds plenty of patients
    z = rzip(part)
    for n in z.namelist():
        m = re.match(r'([^/]+)/([^/]+)/[^/]+\.dcm$', n)
        if m:
            out[m.group(1)].setdefault(m.group(2), []).append(n)
    return z, out


def place(geo, pts):
    """patient coordinates (mm) -> (column, row) on the slice grid of dcm_series"""
    ox, oy = geo['origin'][0], geo['origin'][1]
    col = (pts[:, 0] - ox) / geo['ps'][1] * geo['ori'][0]
    row = (pts[:, 1] - oy) / geo['ps'][0] * geo['ori'][4]
    if geo['ori'][0] < 0:
        col = geo['shape'][2] - 1 - col
    if geo['ori'][4] < 0:
        row = geo['shape'][1] - 1 - row
    return np.stack([col, row], axis=1)


def src_adrenal():
    import pydicom
    z, pats = tcia_series('datasets/adrenal-acc-ct')
    done = 0
    for p in sorted(pats):
        ser = pats[p]
        cts = [k for k in ser if k.startswith('CT_')]
        segs = [k for k in ser if k.startswith('SEG_')]
        if not cts or not segs or done:
            continue
        try:
            seg = pydicom.dcmread(io.BytesIO(z.read(ser[segs[0]][0])))
            ref = str(seg.ReferencedSeriesSequence[0].SeriesInstanceUID)
            ct = None
            for k in cts:
                if str(pydicom.dcmread(io.BytesIO(z.read(ser[k][0])), stop_before_pixels=True).SeriesInstanceUID) == ref:
                    ct = k
            assert ct, 'the outlined series is not here'
            hu, sp, geo = dcm_series([z.read(n) for n in ser[ct]])
            frames = seg.pixel_array
            frames = frames[None] if frames.ndim == 2 else frames
            label = {int(s.SegmentNumber): str(s.SegmentLabel) for s in seg.SegmentSequence}
            lab = np.zeros(hu.shape, np.uint8)
            for i, fg in enumerate(seg.PerFrameFunctionalGroupsSequence):
                pos = [float(v) for v in fg.PlanePositionSequence[0].ImagePositionPatient]
                k = int(np.argmin(np.abs(geo['zs'] - pos[2])))
                assert abs(geo['zs'][k] - pos[2]) < sp[0], 'outline off the scan'
                m = frames[i] > 0
                if geo['ori'][0] < 0:
                    m = m[:, ::-1]
                if geo['ori'][4] < 0:
                    m = m[::-1, :]
                n = int(fg.SegmentIdentificationSequence[0].ReferencedSegmentNumber)
                if re.search(r'mass|tumou?r|carcinoma|acc|adrenal', label[n], re.I):
                    lab[k][m] = 1
            assert lab.any(), 'no tumour outline: %r' % label
            pack('ct-abdomen-adrenal-cancer-1', hu, sp, dict(region='abdomen', h=False, finding='adrenal-cancer', title='Adrenal cancer', src='adrenal', case=p, win=WIN['soft'], contrast=True), lab, {1: 'Adrenocortical carcinoma'}, [1])
            done += 1
        except Exception as e:
            say(p, 'skipped:', repr(e)[:200])
    assert done, 'no adrenal case could be packed'


def src_sarcoma():
    import pydicom
    from PIL import ImageDraw
    z, pats = tcia_series('datasets/soft-tissue-sarcoma')
    done = 0
    for p in sorted(pats):
        ser = pats[p]
        cts = [k for k in ser if k.startswith('CT_')]
        rts = [k for k in ser if k.startswith('RTSTRUCT_')]
        if not cts or not rts or done:
            continue
        try:
            ct = max(cts, key=lambda k: len(ser[k]))
            hu, sp, geo = dcm_series([z.read(n) for n in ser[ct]])
            uids = set(geo['uids'])
            lab = np.zeros(hu.shape, np.uint8)
            for k in rts:
                rt = pydicom.dcmread(io.BytesIO(z.read(ser[k][0])))
                roi = {int(r.ROINumber): str(r.ROIName) for r in rt.StructureSetROISequence}
                for rc in rt.ROIContourSequence:
                    name = roi.get(int(rc.ReferencedROINumber), '')
                    if not re.search(r'gtv.*mass|^gtv', name, re.I):
                        continue
                    for c in getattr(rc, 'ContourSequence', []):
                        ref = str(c.ContourImageSequence[0].ReferencedSOPInstanceUID) if 'ContourImageSequence' in c else ''
                        if ref not in uids:
                            continue
                        pts = np.array([float(v) for v in c.ContourData]).reshape(-1, 3)
                        s = geo['uids'].index(ref)
                        img = Image.new('1', (hu.shape[2], hu.shape[1]), 0)
                        xy = [tuple(v) for v in place(geo, pts)]
                        if len(xy) >= 3:
                            ImageDraw.Draw(img).polygon(xy, outline=1, fill=1)
                        lab[s][np.array(img, dtype=bool)] = 1
                if lab.any():
                    break
            assert lab.any(), 'no outline drawn on this CT'
            pack('ct-leg-sarcoma-1', hu, sp, dict(region='leg', h=False, finding='sarcoma', title='Soft-tissue sarcoma', src='sarcoma', case=p, win=WIN['soft'], contrast=False), lab, {1: 'Sarcoma'}, [1])
            done += 1
        except Exception as e:
            say(p, 'skipped:', repr(e)[:200])
    assert done, 'no sarcoma case could be packed'


def upload():
    files = [f for f in sorted(os.listdir(OUT)) if os.path.isfile(os.path.join(OUT, f))]
    say('files', files)
    if DRY or not files:
        return
    api = HfApi(token=TOKEN)
    ops = [CommitOperationAdd(path_in_repo=OUT_DIR + '/' + f, path_or_fileobj=os.path.join(OUT, f)) for f in files]
    for i in range(8):
        try:
            api.create_commit(OUT_REPO, ops, repo_type='dataset', commit_message='CT cases: ' + os.environ['KEY'])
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
    k = os.environ['KEY']
    {'totalseg': src_ts, 'kidneyct': src_kidney, 'cpaisd': src_stroke, 'adrenal': src_adrenal, 'sarcoma': src_sarcoma}.get(k, lambda: src_msd(k))()
    upload()
