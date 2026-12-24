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
ONLY CASES A MEDICAL PROFESSIONAL CHECKED (owner's rule): every case must name a source in SOURCES below, which says
who looked at it, in the publisher's own terms; pack() refuses anything else. A case is either healthy (a report found no
pathology and nothing abnormal is outlined) or carries a named defect. Sources whose licence allows redistribution only.
An outline of a finding must land on tissue, or the case is refused.
"""
import collections, gzip, hashlib, io, json, os, re, tarfile, time, urllib.error, urllib.parse, urllib.request, zipfile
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


CHANGES = 'Turned to one orientation, cropped to the body, air outside the body cleared, resampled and repacked.'


def say(*a):
    print(*a, flush=True)


# who looked, per source: nothing outside this list can be packed
SOURCES = {
    'totalseg': dict(name='TotalSegmentator CT dataset v2.0.1', url='https://zenodo.org/records/10047292', lic='CC BY 4.0', licUrl='https://creativecommons.org/licenses/by/4.0/',
                     who='The hospital\'s radiology report for this examination recorded no signs of pathology (the dataset\'s paper). The organ outlines were reviewed and corrected by hand, supervised by two physicians with 3 and 6 years in body imaging.'),
    'cpaisd': dict(name='CPAISD: core and penumbra in acute ischaemic stroke', url='https://zenodo.org/records/10892316', lic='CC BY 4.0', licUrl='https://creativecommons.org/licenses/by/4.0/',
                   who='A radiologist with 10 years of experience marked every slice, comparing with CT perfusion maps.'),
    'kidneyct': dict(name='Kidney CT volumes: stone or tumour', url='https://data.mendeley.com/datasets/5tw5fd4g59', lic='CC BY 4.0', licUrl='https://creativecommons.org/licenses/by/4.0/',
                     who='Radiology specialists gave this examination its diagnosis. The source does not mark where it is.'),
    'msd-lung': dict(name='Medical Segmentation Decathlon, lung', url='http://medicaldecathlon.com/', lic='CC BY-SA 4.0', licUrl='https://creativecommons.org/licenses/by-sa/4.0/', who='An expert thoracic radiologist marked the tumour on a representative slice.'),
    'msd-liver': dict(name='Medical Segmentation Decathlon, liver', url='http://medicaldecathlon.com/', lic='CC BY-SA 4.0', licUrl='https://creativecommons.org/licenses/by-sa/4.0/', who='Radiologists annotated the liver and its tumours.'),
    'msd-pancreas': dict(name='Medical Segmentation Decathlon, pancreas', url='http://medicaldecathlon.com/', lic='CC BY-SA 4.0', licUrl='https://creativecommons.org/licenses/by-sa/4.0/', who='An expert abdominal radiologist outlined the pancreas and the mass (a cyst or a tumour), slice by slice.'),
    'msd-colon': dict(name='Medical Segmentation Decathlon, colon', url='http://medicaldecathlon.com/', lic='CC BY-SA 4.0', licUrl='https://creativecommons.org/licenses/by-sa/4.0/', who='An expert radiologist in body imaging outlined the primary tumour.'),
    'adrenal': dict(name='Adrenal-ACC-Ki67-Seg (The Cancer Imaging Archive)', url='https://www.cancerimagingarchive.net/collection/adrenal-acc-ki67-seg/', lic='CC BY 4.0', licUrl='https://creativecommons.org/licenses/by/4.0/',
                    who='Outlines made semi-automatically, then refined by hand by an experienced radiologist.'),
    'sarcoma': dict(name='Soft-tissue-Sarcoma (The Cancer Imaging Archive)', url='https://www.cancerimagingarchive.net/collection/soft-tissue-sarcoma/', lic='CC BY 3.0', licUrl='https://creativecommons.org/licenses/by/3.0/',
                    who='An expert radiation oncologist drew the tumour outline on this patient\'s MRI; the publisher\'s file places it on this CT.'),
}
SOURCES['chaos'] = dict(name='CHAOS: healthy abdominal organs', url='https://zenodo.org/records/3431873', lic='CC BY-NC-SA 4.0', licUrl='https://creativecommons.org/licenses/by-nc-sa/4.0/',
                        who='A potential liver donor with a healthy liver: no tumours, lesions or other disease (the publisher). The liver was outlined slice by slice by three radiology experts with 10, 12 and 28 years, by majority.')
NC_DIR = 'scans/ct-noncommercial'   # non-commercial sources are kept apart, so they can be removed in one step
FAILED = []   # regions or sources that could not be packed: the run ends red, after keeping what did pack


# ---------------------------------------------------------------- reading the sources

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def locate(path):
    """the address the file is really served from (the key never goes to that second host)"""
    url = 'https://huggingface.co/datasets/%s/resolve/main/%s' % (SRC_REPO, path)
    head = dict(UA, Authorization='Bearer ' + TOKEN) if TOKEN else dict(UA)
    opener = urllib.request.build_opener(_NoRedirect)
    err = 'too many redirects'
    for i in range(8):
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
            try:
                d = fetch(self.url, self.head, {'Range': 'bytes=%d-%d' % (self.p, end)}).read()
            except Exception as e:
                say('  read again:', repr(e)[:80])
                d = b''
            if len(d) == end - self.p + 1:
                break
            time.sleep(3 * (i + 1))
        else:
            raise SystemExit('short read in ' + self.path)
        b[:len(d)] = d
        self.p += len(d)
        return len(d)


class Stream(io.RawIOBase):
    """a very large file read once from the start, picked up where it stopped if the connection drops"""

    def __init__(self, path):
        self.f = Ranged(path)
        self.r = None

    def readable(self):
        return True

    def readinto(self, b):
        if self.f.p >= self.f.n:
            return 0
        for i in range(30):
            try:
                if self.r is None:
                    if time.time() - self.f.at > 1800:
                        self.f._where()
                    self.r = fetch(self.f.url, self.f.head, {'Range': 'bytes=%d-' % self.f.p} if self.f.p else None)
                n = self.r.readinto(b)
                if n:
                    self.f.p += n
                    return n
                self.r = None
            except Exception as e:
                say('  stream again at', self.f.p, repr(e)[:80])
                self.r = None
                time.sleep(min(60, 5 * (i + 1)))
        raise SystemExit('the stream kept failing: ' + self.f.path)


def rzip(path):
    return zipfile.ZipFile(io.BufferedReader(Ranged(path), 1 << 20))


def hf_list(folder):
    url = 'https://huggingface.co/api/datasets/%s/tree/main/%s?recursive=true' % (SRC_REPO, folder)
    head = dict(UA, Authorization='Bearer ' + TOKEN) if TOKEN else UA
    return [x['path'] for x in json.load(fetch(url, head)) if x['type'] == 'file']


# ---------------------------------------------------------------- one packed case

def body_mask(hu, keep=None):
    """the patient: the largest connected thing denser than fat-air, filled slice by slice; the table and the room are left out"""
    small = hu[:, ::2, ::2] > -500
    for z in range(small.shape[0]):   # a table or mattress is a thin shell; it goes before the patient is chosen
        small[z] = ndimage.binary_opening(small[z])
    lab, n = ndimage.label(small)
    if n > 1:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        small = np.isin(lab, np.flatnonzero(sizes > 0.02 * sizes.max()))
    for z in range(small.shape[0]):   # widened first, so a small gap in the skin does not let a lung count as outside
        wide = ndimage.binary_dilation(small[z], iterations=3)
        small[z] = ndimage.binary_fill_holes(wide)
    up = np.repeat(np.repeat(small, 2, axis=1), 2, axis=2)[:, :hu.shape[1], :hu.shape[2]]
    if keep is not None:
        up |= ndimage.binary_dilation(keep, iterations=2)   # an outlined organ or finding is never touched
    return up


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


def spot(m):
    """[x, y, z] of a voxel inside the structure: on its widest slice, the one nearest that slice's middle"""
    z = int(m.sum(axis=(1, 2)).argmax())
    yy, xx = np.nonzero(m[z])
    j = int(np.argmin((yy - yy.mean()) ** 2 + (xx - xx.mean()) ** 2))
    return [int(xx[j]), int(yy[j]), z]


# sources whose OWN publisher says these scans are normal, on the word of medical professionals. One line goes in
# only after it is read on the publisher's page: a healthy case from any other source is refused, whatever its table says.
NORMAL_BY = {
    # chaos.grand-challenge.org/Data: "potential liver donors, who have healthy (no tumors, lesions or any other diseases) liver";
    # the challenge paper (arXiv 2001.06535, with a university radiology department): "healthy abdomen organs without any pathological abnormalities"
    'chaos': 'liver donor candidates, University radiology department',
    # arXiv 2208.05868: 404 patients "showed no signs of pathology" by their radiologic reports; approved by the site's owner 2026-12-24
    'totalseg': 'hospital radiology report: no signs of pathology',
}


def metal(hu, sp):
    """mm3 of metal inside the patient (bone stays under 2500 HU): implants, clips, wires, fillings"""
    return float(((hu >= 2500) & body_mask(hu)).sum()) * sp[0] * sp[1] * sp[2]


def placeholder_spacing(sp):
    """a voxel size of exactly 1 x 1 x 1 mm in these collections is a filler, not a measurement: the scan would show stretched"""
    return bool(np.allclose(sp, 1.0, atol=1e-6))


def pack(cid, hu, sp, meta, lab=None, names=None, finding_labels=()):
    """hu [z][y][x] int16, sp (dz, dy, dx) in mm, already turned head first, front first, patient's right first"""
    assert not meta['h'] or meta['src'] in NORMAL_BY, 'no medical professional declared this normal: ' + meta['src']
    src = SOURCES[meta['src']]   # a source that is not on the list stops here
    assert meta['h'] is True or (meta.get('finding') and meta.get('title')), cid + ': neither healthy nor a named defect'
    assert not (meta['h'] and finding_labels), cid + ': a healthy case with an outlined finding'
    hu = np.clip(hu, -1024, 3071).astype(np.int16)
    assert hu.ndim == 3 and min(hu.shape) >= 8, 'not a volume: %r' % (hu.shape,)
    assert not meta['h'] or metal(hu, sp) <= 60, cid + ': metal inside the patient, so it is not shown as healthy'
    assert lab is None or lab.shape == hu.shape, cid + ': outlines and scan differ %r %r' % (lab.shape, hu.shape)
    body = body_mask(hu, None if lab is None else lab > 0)
    hu = np.where(body, hu, np.int16(-1024))
    zz, yy, xx = [np.flatnonzero(body.any(axis=a)) for a in ((1, 2), (0, 2), (0, 1))]
    cut = tuple(slice(max(0, v[0] - 3), min(hu.shape[i], v[-1] + 4)) for i, v in enumerate((zz, yy, xx)))
    hu = hu[cut]
    if lab is not None:
        lab = lab[cut]
    base_sp = tuple(float(s) for s in sp)
    new = None
    for s in (0, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.5, 1.7, 2.0, 2.4):
        step = tuple(max(b, s) for b in base_sp)
        if step == new:
            continue
        new = step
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
    out = dict(meta, id=cid, who=src['who'], changes=CHANGES, source=dict(name=src['name'], url=src['url'], lic=src['lic'], licUrl=src['licUrl']), nx=h2.shape[2], ny=h2.shape[1], nz=h2.shape[0], sp=[round(sp2[2], 4), round(sp2[1], 4), round(sp2[0], 4)],
               vol=dict(sha=hashlib.sha256(blob).hexdigest(), bytes=len(blob)))
    l2 = None
    if lab is not None:
        l2, _ = at_spacing(lab, base_sp, new, 0)
        l2 = l2.astype(np.uint8)
        assert l2.shape == h2.shape, 'organ map and scan differ: %r %r' % (l2.shape, h2.shape)
        present = [int(i) for i in np.unique(l2) if i]
        lblob = gz(l2.tobytes())
        where = {i: spot(l2 == i) for i in present}
        out['lab'] = dict(sha=hashlib.sha256(lblob).hexdigest(), bytes=len(lblob))
        out['names'] = [dict(i=i, name=names[i], color=colour(i), at=where[i], **({'finding': True} if i in finding_labels else {})) for i in present]
        hit = np.isin(l2, list(finding_labels))
        if finding_labels and hit.any():
            med = float(np.median(h2[hit]))
            say('  finding: %d voxels, median %d HU' % (int(hit.sum()), med))
            assert -700 < med < 1200, cid + ': the outlined finding does not lie on tissue'
            out['focus'] = spot(hit)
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
    if l2 is not None:
        say('  named:', '; '.join(n['name'] for n in out['names']))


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
    return (a.astype(np.uint8) if mask else np.clip(np.rint(a), -32768, 32767).astype(np.int16)), (sz, sy, sx)


# ---------------------------------------------------------------- the sources

WIN = dict(brain=[40, 80], angio=[80, 320], stroke=[35, 40], lung=[-600, 1500], soft=[50, 400], media=[50, 350], liver=[80, 160], bone=[400, 1800])

TS_PICK = [   # id, region, study types, window, title
    ('ct-head-normal-1', 'head', ['ct angiography head'], 'angio', 'Head, with contrast in the arteries'),
    ('ct-neck-normal-1', 'neck', ['ct neck'], 'soft', 'Neck'),
    ('ct-chest-normal-1', 'chest', ['ct thorax-chest', 'ct thorax', 'ct chest', 'ct thorax-neck', 'ct thorax-abdomen', 'ct thorax-abdomen-pelvis', 'ct neck-thorax-abdomen-pelvis'], 'lung', 'Chest'),
    ('ct-heart-normal-1', 'heart', ['ct heart', 'ct heart-thorakale aorta'], 'media', 'Heart and great vessels'),
    ('ct-abdomen-normal-1', 'abdomen', ['ct abdomen-pelvis'], 'soft', 'Abdomen and pelvis'),
    ('ct-spine-normal-1', 'spine', ['ct spine'], 'bone', 'Spine'),
    ('ct-pelvis-normal-1', 'pelvis', ['ct pelvis'], 'soft', 'Pelvis'),
    ('ct-leg-normal-1', 'leg', ['ct angiography pelvis-leg', 'ct angiography neck-thx-abd-pelvis-leg'], 'soft', 'Pelvis and legs, with contrast'),
]


def ts_name(f):
    n = f.replace('_', ' ').replace('autochthon', 'deep back muscle').replace('clavicula', 'clavicle').replace('iliac vena', 'iliac vein')
    n = re.sub(r'^hip (left|right)$', r'hip bone \1', n)
    n = re.sub(r'^rib (left|right) (\d+)$', r'\1 rib \2', n)
    m = re.match(r'(.*) (left|right)$', n)
    if m:
        n = m.group(2) + ' ' + m.group(1)
    n = re.sub(r'^vertebrae ([CTLS]\d+)$', r'\1 vertebra', n)
    return n[:1].upper() + n[1:]


TS_REJECT = {   # looked at and refused: something is visibly there, whatever the source's table says
    's0062': 'a metal implant at the right hip',
    's1167': 'a central venous line is visible in the chest',
    's0057': 'called a chest scan but shows mostly the upper abdomen and lung bases',
    's0036': 'so grainy that the spine cannot be read properly',
}


def src_ts():
    import csv
    z = rzip('datasets/totalsegmentator-v2.0.1/Totalsegmentator_dataset_v201.zip')
    info = {i.filename: i for i in z.infolist()}
    rows = list(csv.DictReader(io.StringIO(z.read('meta.csv').decode('utf-8-sig')), delimiter=';'))
    healthy = [r for r in rows if r['pathology'] == 'no_pathology' and r['pathology_location'] == 'no_location' and r['image_id'] + '/ct.nii.gz' in info]
    say('cases whose report records no pathology:', len(healthy))
    used = set()
    for cid, region, kinds, win, title in TS_PICK:
        c = [r for r in healthy if r['study_type'].strip() in kinds and r['image_id'] not in used]
        grown = [r for r in c if 18 <= float(r['age'] or 0) <= 65] or c
        grown.sort(key=lambda r: -info[r['image_id'] + '/ct.nii.gz'].file_size)
        order = grown[1:] + grown[:1]   # the second largest first: full cover without the oddest one
        order = [r for r in order if r['image_id'] not in TS_REJECT]
        for r in order[:80]:
            sid = r['image_id']
            segs = sorted(n for n in info if n.startswith(sid + '/segmentations/') and n.endswith('.nii.gz'))
            cyst = [n for n in segs if 'cyst' in n and turned_nifti(z.read(n), mask=True)[0].any()]
            if cyst:   # an outlined cyst is a finding, so this one is not "completely healthy"
                say(cid, 'passed over', sid, ': a cyst is outlined')
                continue
            hu, sp = turned_nifti(z.read(sid + '/ct.nii.gz'))
            mm3 = metal(hu, sp)
            if mm3 > 60:   # an implant, clips or wires: not "completely healthy"
                say(cid, 'passed over', sid, ': %d mm3 of metal in the body' % mm3)
                continue
            lab = np.zeros(hu.shape, np.uint8)
            names, k = {}, 0
            for n in segs:
                if 'cyst' in n:
                    continue
                m, _ = turned_nifti(z.read(n), mask=True)
                if m.shape != hu.shape or not m.any():
                    continue
                k += 1
                lab[m > 0] = k
                names[k] = ts_name(n.rsplit('/', 1)[1][:-7])
            if k < 3:
                say(cid, 'passed over', sid, ': only', k, 'organs outlined')
                continue
            if region == 'chest':   # "thorax" scans in this set can be mostly upper abdomen: a chest case must hold the lungs
                lungs = [i for i, n in names.items() if 'lung' in n.lower()]
                litres = float(np.isin(lab, lungs).sum()) * float(np.prod(sp)) / 1e6
                if litres < 2.5:
                    say(cid, 'passed over', sid, ': only %.1f litres of lung in the picture' % litres)
                    continue
                z_ = np.where(np.isin(lab, lungs).any(axis=(1, 2)))[0]   # a longer scan is cut to the lungs, with 30 mm either side
                pad = int(round(30 / sp[0]))
                lo, hi = max(0, int(z_[0]) - pad), min(hu.shape[0], int(z_[-1]) + 1 + pad)
                hu, lab = hu[lo:hi], lab[lo:hi]
                here = set(int(v) for v in np.unique(lab))
                names = {i: n for i, n in names.items() if i in here}
            used.add(sid)
            say(cid, '<-', sid, r['study_type'], r['age'], r['gender'], k, 'organs')
            pack(cid, hu, sp, dict(region=region, h=True, title=title, src='totalseg', case=sid, win=WIN[win], age=int(float(r['age'] or 0)), sex=r['gender'].upper(), contrast=True if 'angiography' in r['study_type'] else None), lab, names)
            break
        else:
            say('NO ELIGIBLE HEALTHY CASE for', region)
            FAILED.append(region)


MSD = {
    'msd-lung': ('datasets/msd-lung/Task06_Lung.tar', 'chest', 'lung-cancer', 'lung', {1: 'Lung cancer'}, [1], 'Lung cancer', 2),
    'msd-liver': ('datasets/msd-liver/Task03_Liver.tar', 'abdomen', 'liver-tumour', 'liver', {1: 'Liver', 2: 'Liver tumour'}, [2], 'Liver tumour', 1),
    'msd-pancreas': ('datasets/msd-pancreas/Task07_Pancreas.tar', 'abdomen', 'pancreas-mass', 'soft', {1: 'Pancreas', 2: 'Pancreatic mass (cyst or tumour)'}, [2], 'Pancreatic mass (cyst or tumour)', 1),
    'msd-colon': ('datasets/msd-colon/Task10_Colon.tar', 'abdomen', 'colon-cancer', 'soft', {1: 'Colon cancer'}, [1], 'Colon cancer', 1),
}


def src_msd(key):
    path, region, finding, win, names, marks, title, want = MSD[key]
    got = collections.defaultdict(dict)
    ids = []
    listed = None
    with tarfile.open(fileobj=io.BufferedReader(Stream(path), 1 << 22), mode='r|*') as t:
        for m in t:
            if m.isfile() and re.search(r'(^|/)dataset\.json$', m.name) and '/._' not in m.name:
                listed = json.load(t.extractfile(m)).get('labels')
                say('the set\'s own labels:', listed)
                continue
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
    if listed:   # label numbers must mean what we say they mean
        assert sorted(int(k) for k in listed if int(k)) == sorted(names), 'unexpected labels: %r' % listed
        for k in marks:
            assert re.search(r'cancer|tumou?r', str(listed[str(k)]), re.I), 'label %d is %r' % (k, listed[str(k)])
    import nibabel as nib
    sized = []
    for i in full:
        im, lm = nib.load(got[i]['imagesTr']), nib.load(got[i]['labelsTr'])
        if im.shape != lm.shape or not np.allclose(im.affine, lm.affine, atol=1e-2):
            say(i, 'passed over: its outline is not on the same grid as its scan')
            continue
        m, sp = turned_nifti(got[i]['labelsTr'], mask=True)
        if placeholder_spacing(sp):
            say(i, 'passed over: its file gives no real voxel size')
            continue
        hit = np.isin(m, marks)
        v = float(hit.sum() * sp[0] * sp[1] * sp[2])
        if v < 500:   # at least half a millilitre of outlined tumour, or it is not shown as diseased
            continue
        if 1 in names and 1 not in marks:   # inside an organ (liver, pancreas): it must stand out from the organ
            hu, _ = turned_nifti(got[i]['imagesTr'])
            organ = m == 1
            seen = abs(float(np.median(hu[hit])) - float(np.median(hu[organ]))) if organ.any() else 0
            say(i, 'tumour %.1f ml, %d HU from the organ around it' % (v / 1000, seen))
            if seen < (20 if key == 'msd-liver' else 15) or v > 0.3 * float(organ.sum() + hit.sum()) * sp[0] * sp[1] * sp[2]:
                continue
        sized.append((v, i))
    sized.sort(reverse=True)
    assert sized, 'no case with a clear tumour in ' + path
    picks = [i for v, i in sized[1:1 + want]] or [sized[0][1]]   # clear, but not the most distorted one
    for n, i in enumerate(picks, 1):
        hu, sp = turned_nifti(got[i]['imagesTr'])
        lab, _ = turned_nifti(got[i]['labelsTr'], mask=True)
        pack('ct-%s-%s-%d' % (region, finding, n), hu, sp, dict(region=region, h=False, finding=finding, title=title, src=key, case=i, win=WIN[win], contrast=True if region == 'abdomen' else None), lab, names, marks)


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
    contrast = True if str(getattr(ds[0], 'ContrastBolusAgent', '') or '').strip() else None
    geo = dict(zs=zs, origin=origin, ps=ps, ori=ori, shape=hu.shape, uids=[str(d.SOPInstanceUID) for d in ds], contrast=contrast,
               turn=lambda m: m[::-1 if ori[4] < 0 else 1, ::-1 if ori[0] < 0 else 1])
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
        assert json.loads(str(d['config']))['ORIENT'] == 'LPS', 'another orientation than the one this was read as'
        hu = np.flip(hu, axis=0)   # stored feet first (LPS); front first and patient's right first already
        pack('ct-abdomen-%s-1' % finding, np.ascontiguousarray(hu), (sz, sy, sx), dict(region='abdomen', h=False, finding=finding, title=title, src='kidneyct', case=r['case_id'], win=WIN[win], age=int(float(r['age'] or 0)), sex=r['sex'], contrast=r['contrast'] == 'yes'))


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
    import pydicom
    pool = [r for r in rows if r['name'] in studies and r['lethality'] == 'False']
    ranked = []
    for r in pool[:16]:
        area = [0, 0]
        for _, base in studies[r['name']]:
            m = np.load(io.BytesIO(z.read(base + 'mask.npz')), allow_pickle=False)
            m = m[m.files[0]]
            area = [area[0] + int((m == 1).sum()), area[1] + int((m == 2).sum())]
        say('study', r['name'][-12:], 'core', area[0], 'penumbra', area[1], 'age', r['age'], r['sex'], 'nihss', r['nihss'])
        if 2000 < area[0] < 120000 and area[1] > area[0]:
            ranked.append((area[0], r['name'], r))
    for _, name, r in sorted(ranked, reverse=True):
        try:
            blobs = [z.read(base + 'raw.dcm') for _, base in studies[name]]
            masks = [np.load(io.BytesIO(z.read(base + 'mask.npz')), allow_pickle=False) for _, base in studies[name]]
            uid_mask = {str(pydicom.dcmread(io.BytesIO(b), stop_before_pixels=True).SOPInstanceUID): m[m.files[0]] for b, m in zip(blobs, masks)}
            hu, sp, geo = dcm_series(blobs)
            lab = np.stack([geo['turn'](uid_mask[u]) for u in geo['uids']]).astype(np.uint8)
            assert lab.shape == hu.shape and set(np.unique(lab)) <= {0, 1, 2}, 'mask does not fit: %r %r' % (lab.shape, np.unique(lab))
            core = lab == 1
            edge = ndimage.binary_dilation(core, structure=np.ones((1, 5, 5))) & ~core
            inside = float((lab[edge] == 2).mean())   # "delineated areas of penumbra and core (one within the other)"
            say(name[-12:], 'border of value 1 that is value 2: %.2f' % inside)
            assert inside > 0.6, 'value 1 does not sit inside value 2'
            pack('ct-head-stroke-1', hu, sp, dict(region='head', h=False, finding='stroke', title='Acute ischaemic stroke', src='cpaisd', case=name[-12:], win=WIN['stroke'], age=int(r['age']), sex=r['sex'], contrast=False), lab, {1: 'Infarct core', 2: 'Penumbra'}, [1])
            return
        except Exception as e:
            say(name[-12:], 'skipped:', repr(e)[:200])
    raise SystemExit('no stroke study could be packed')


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
            shared = seg.SharedFunctionalGroupsSequence[0]
            assert frames.shape[1:] == hu.shape[1:], 'outline size differs'
            assert np.allclose([float(v) for v in shared.PlaneOrientationSequence[0].ImageOrientationPatient], geo['ori'], atol=0.01), 'outline turned differently'
            assert np.allclose([float(v) for v in shared.PixelMeasuresSequence[0].PixelSpacing], geo['ps'], atol=0.001), 'outline pixels differ'
            label = {int(s.SegmentNumber): str(s.SegmentLabel) for s in seg.SegmentSequence}
            lab = np.zeros(hu.shape, np.uint8)
            for i, fg in enumerate(seg.PerFrameFunctionalGroupsSequence):
                pos = [float(v) for v in fg.PlanePositionSequence[0].ImagePositionPatient]
                assert np.allclose(pos[:2], geo['origin'][:2], atol=0.5), 'outline shifted'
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
            pack('ct-abdomen-adrenal-cancer-1', hu, sp, dict(region='abdomen', h=False, finding='adrenal-cancer', title='Adrenocortical carcinoma', src='adrenal', case=p, win=WIN['soft'], contrast=geo['contrast']), lab, {1: 'Adrenocortical carcinoma'}, [1])
            done += 1
        except Exception as e:
            say(p, 'skipped:', repr(e)[:200])
    assert done, 'no adrenal case could be packed'


def sheet_rows(data):
    """the first sheet of an .xlsx as lists of text"""
    import xml.etree.ElementTree as ET
    x = zipfile.ZipFile(io.BytesIO(data))
    ns = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    strings = [''.join(t.text or '' for t in si.iter(ns + 't')) for si in ET.fromstring(x.read('xl/sharedStrings.xml')).findall(ns + 'si')]
    out = []
    for row in ET.fromstring(x.read('xl/worksheets/sheet1.xml')).iter(ns + 'row'):
        vals = []
        for c in row.findall(ns + 'c'):
            v = c.find(ns + 'v')
            v = '' if v is None else v.text
            vals.append(strings[int(v)] if c.get('t') == 's' and v else v)
        out.append(vals)
    return out


def src_sarcoma():
    import pydicom
    from PIL import ImageDraw
    folder = 'datasets/soft-tissue-sarcoma'
    url, head = locate(folder + '/INFOclinical_STS.xlsx')
    rows = sheet_rows(fetch(url, head).read())
    at = {h.strip(): i for i, h in enumerate(rows[0])}
    info = {r[at['Patient ID']]: r for r in rows[1:] if r and len(r) > at['Site of primary STS']}
    z, pats = tcia_series(folder)
    done = 0
    for p in sorted(pats):
        ser = pats[p]
        cts = [k for k in ser if k.startswith('CT_')]
        rts = [k for k in ser if k.startswith('RTSTRUCT_')]
        if done or not cts or not rts or p not in info:
            continue
        site = info[p][at['Site of primary STS']].strip().lower()
        kind = info[p][at['Histological type']].strip().lower()
        if 'thigh' not in site:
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
                    if not re.match(r'gtv', name, re.I) or re.search(r'o?edema', name, re.I):
                        continue   # the tumour only, never the swelling around it
                    for c in getattr(rc, 'ContourSequence', []):
                        ref = str(c.ContourImageSequence[0].ReferencedSOPInstanceUID) if 'ContourImageSequence' in c else ''
                        if ref not in uids:
                            continue
                        pts = np.array([float(v) for v in c.ContourData]).reshape(-1, 3)
                        i = geo['uids'].index(ref)
                        assert abs(float(np.median(pts[:, 2])) - geo['zs'][i]) < sp[0], 'outline off its slice'
                        img = Image.new('1', (hu.shape[2], hu.shape[1]), 0)
                        xy = [tuple(v) for v in place(geo, pts)]
                        if len(xy) >= 3:
                            ImageDraw.Draw(img).polygon(xy, outline=1, fill=1)
                        lab[i][np.array(img, dtype=bool)] = 1
                if lab.any():
                    break
            assert lab.any(), 'no tumour outline drawn on this CT'
            zz = np.flatnonzero(lab.any(axis=(1, 2)))
            pad = int(round(90 / sp[0]))   # the thigh around the tumour, not the whole body
            cut = slice(max(0, zz[0] - pad), min(hu.shape[0], zz[-1] + pad + 1))
            side = 'right' if 'right' in site else 'left'
            pack('ct-thigh-sarcoma-1', hu[cut], sp, dict(region='thigh', h=False, finding='sarcoma', title='Soft-tissue sarcoma of the %s thigh (%s)' % (side, kind),
                 src='sarcoma', case=p, win=WIN['soft'], contrast=geo['contrast']), lab[cut], {1: 'Sarcoma'}, [1])
            done += 1
        except Exception as e:
            say(p, 'skipped:', repr(e)[:200])
    assert done, 'no sarcoma case could be packed'


def src_chaos():
    """a healthy upper abdomen from the portal venous CT of a liver donor candidate, the liver named"""
    import pydicom
    z = rzip('datasets/chaos-noncommercial/CHAOS_Train_Sets.zip')
    cases = collections.defaultdict(lambda: ([], []))
    for n in z.namelist():
        m = re.match(r'Train_Sets/CT/(\d+)/(DICOM_anon/[^/]+\.dcm|Ground/[^/]+\.png)$', n)
        if m:
            cases[int(m.group(1))][0 if m.group(2).startswith('DICOM') else 1].append(n)
    for cid in sorted(cases, key=lambda c: (-len(cases[c][0]), c)):   # the most slices first: the finest through the body
        try:
            dcms, gts = sorted(cases[cid][0]), sorted(cases[cid][1])
            assert len(dcms) == len(gts) and dcms, 'slices and outlines differ in number'
            blobs = [z.read(n) for n in dcms]
            of = {str(pydicom.dcmread(io.BytesIO(b), stop_before_pixels=True).SOPInstanceUID): g for b, g in zip(blobs, gts)}
            hu, sp, geo = dcm_series(blobs)
            lab = np.stack([geo['turn'](np.array(Image.open(io.BytesIO(z.read(of[u])))) > 0) for u in geo['uids']]).astype(np.uint8)
            assert lab.shape == hu.shape, 'outline and scan differ %r %r' % (lab.shape, hu.shape)
            # outlines are paired to slices by file order; a wrong pairing puts them on air, fat and bone
            on = hu[lab > 0]
            share = float(((on > 40) & (on < 250)).mean()) if on.size else 0.0
            say('donor', cid, 'slices', len(dcms), 'spacing', [round(v, 3) for v in sp], 'liver %.0f ml' % (on.size * sp[0] * sp[1] * sp[2] / 1000), 'on enhanced tissue %.3f' % share)
            assert share > 0.95, 'the liver outline does not sit on the liver'
            pack('ct-abdomen-normal-1', hu, sp, dict(region='abdomen', h=True, finding=None, title='Upper abdomen, healthy liver', src='chaos', case='donor-%d' % cid, win=WIN['soft'], contrast=True), lab, {1: 'Liver'})
            return
        except Exception as e:
            say('donor', cid, 'skipped:', repr(e)[:200])
    raise SystemExit('no healthy abdomen could be packed')


def upload():
    files = [f for f in sorted(os.listdir(OUT)) if os.path.isfile(os.path.join(OUT, f))]
    say('files', files)
    if DRY or not files:
        return
    api = HfApi(token=TOKEN)
    into = NC_DIR if 'NC' in SOURCES[os.environ['KEY']]['lic'] else OUT_DIR
    ops = [CommitOperationAdd(path_in_repo=into + '/' + f, path_or_fileobj=os.path.join(OUT, f)) for f in files]
    for i in range(8):
        try:
            api.create_commit(OUT_REPO, ops, repo_type='dataset', commit_message='CT cases: ' + os.environ['KEY'])
            break
        except Exception as e:
            say('commit retry', i + 1, repr(e)[:200])
            time.sleep(60 * (i + 1))
    else:
        raise SystemExit('could not commit')
    have = {x.path: x for x in api.list_repo_tree(OUT_REPO, into, repo_type='dataset')}
    for f in files:
        x = have.get(into + '/' + f)
        assert x and x.size == os.path.getsize(os.path.join(OUT, f)), 'missing or wrong size after upload: ' + f
    say('uploaded and checked', len(files))


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    k = os.environ['KEY']
    {'totalseg': src_ts, 'kidneyct': src_kidney, 'cpaisd': src_stroke, 'adrenal': src_adrenal, 'sarcoma': src_sarcoma, 'chaos': src_chaos}.get(k, lambda: src_msd(k))()
    upload()
    if FAILED:
        raise SystemExit('could not fill: ' + ', '.join(FAILED))
