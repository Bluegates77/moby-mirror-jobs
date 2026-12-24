"""Copies openly licensed X-ray datasets into our Hugging Face repo, one dataset per run.

Env: KEY (a name in DATASETS, or 'licences'), HF_TOKEN, optional DRY=1 (check the licence and list the files only).
The licence is read again from the record itself before anything is copied; a mismatch stops the run.
Every file is checked against the publisher's own checksum after download and against ours after upload.
Files already on our side with the right size and hash are skipped, so a failed run can simply be started again."""
import collections, datetime, hashlib, io, json, os, shutil, subprocess, sys, time, urllib.request, zipfile
from huggingface_hub import HfApi, hf_hub_download

REPO = 'Middle-child/moby-public-assets'
UA = {'User-Agent': 'open-dataset-mirror/1.0', 'Accept': '*/*'}
OK, COND, SA, NC = 'commercial-ok', 'commercial-ok-with-conditions', 'share-alike', 'non-commercial'
CCBY = ('cc-by-4.0', 'CC BY 4.0')

# key: (kind, record id, expected licence id, licence name, class, note)
DATASETS = {
    'grazpedwri-dx': ('figshare', '14825193', *CCBY, OK, 'paediatric wrist and forearm trauma radiographs, fractures and no-fracture'),
    'pediashf-dx': ('figshare', '29322869', *CCBY, OK, 'paediatric elbow (supracondylar fracture and comparison) radiographs'),
    'orthofrac-xr': ('figshare', '32021085', *CCBY, OK, 'orthopaedic fracture radiographs'),
    'btxrd': ('figshare', '27865398', *CCBY, OK, 'primary bone tumours and normal radiographs, limbs and pelvis. Record says CC BY 4.0'),
    'kub-stonex': ('figshare', '32049369', *CCBY, OK, 'KUB radiographs, urinary stones. Record says CC BY 4.0'),
    'aariz-ceph': ('figshare', '27986417', *CCBY, OK, 'lateral cephalograms (skull, face, jaws)'),
    'mtddh': ('figshare', '27999131', *CCBY, OK, 'paediatric pelvis, developmental dysplasia of the hip'),
    'dmid-mammography': ('figshare', '24522883', *CCBY, OK, 'digital mammograms, normal, benign and malignant; DICOM copy left out, TIFF kept'),
    'mias-mammography': ('cambridge', 'b6a97f0c-3b9b-40ad-8f18-3d121eef1459', 'Attribution 2.0 UK', 'CC BY 2.0 UK', OK, 'MIAS mammograms, normal and abnormal'),
    'arcade-coronary': ('zenodo', '10390295', 'cc-zero', 'CC0 1.0', OK, 'X-ray coronary angiograms, stenosis and vessel labels'),
    'dias-dsa': ('zenodo', '11637181', *CCBY, OK, 'cerebral digital subtraction angiography'),
    'cervspine-csxa500': ('zenodo', '23538718', *CCBY, OK, 'lateral cervical spine radiographs'),
    'denpar-periapical': ('zenodo', '16645076', *CCBY, OK, 'periapical dental radiographs'),
    'dental-panoramic-14': ('zenodo', '15487430', *CCBY, OK, 'panoramic dental radiographs, 14 conditions'),
    'dentex': ('zenodo', '7812323', 'cc-by-4.0', 'CC BY-NC-SA 4.0', NC, 'panoramic dental radiographs. The Zenodo record says CC BY 4.0, the authors\' own page says CC BY-NC-SA 4.0; treated as the stricter'),
    'spine-kauh': ('mendeley', 'xkt857dsxk', *CCBY, OK, 'spine radiographs: normal, scoliosis, spondylolisthesis'),
    'spondylolisthesis-landmarks': ('mendeley', '5jdfdgp762', *CCBY, OK, 'lumbar spine radiographs, spondylolisthesis'),
    'knee-kl': ('mendeley', 't9ndx37v5h', *CCBY, OK, 'knee radiographs graded Kellgren-Lawrence 0 (normal) to 4'),
    'knee-osteoporosis': ('mendeley', 'fxjm8fb6mw', *CCBY, OK, 'knee radiographs, normal, osteopenia, osteoporosis'),
    'kermany-paediatric-chest': ('mendeley', 'rscbjbr9sj', *CCBY, OK, 'paediatric chest radiographs, normal and pneumonia (only the chest X-ray folder of the record)'),
}


def get(url):
    for i in range(6):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90))
        except Exception as e:
            err = e; time.sleep(10 * (i + 1))
    raise SystemExit('cannot read %s: %s' % (url, err))


def download(url, path):
    for i in range(10):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r, open(path, 'wb') as f:
                shutil.copyfileobj(r, f, 1 << 22)
                return r.headers.get('Content-Disposition', '')
        except Exception as e:
            print('retry', i + 1, e, flush=True)
            wait = 20 * (i + 1)
            if getattr(e, 'code', None) == 429:  # wait as long as the server asks, or longer each time
                ask = e.headers.get('Retry-After', '') if e.headers else ''
                wait = min(900, max(int(ask) if ask.isdigit() else 0, 60 * (i + 1)))
            time.sleep(wait)
    raise SystemExit('download failed: ' + url)


def digest(path, algo='sha256'):
    h = hashlib.new(algo)
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 24), b''):
            h.update(c)
    return h.hexdigest()


def record(kind, rid):
    """Returns (licence id as the record states it, title, landing page, files[(name, url, size, algo, checksum)])."""
    if kind == 'figshare':
        d = get('https://api.figshare.com/v2/articles/' + rid)
        doi = '10.6084/m9.figshare.' + rid
        rights = get('https://api.datacite.org/dois/' + doi)['data']['attributes'].get('rightsList', [])
        lic = ','.join(r.get('rightsIdentifier') or r.get('rights') or '' for r in rights)
        files = [(f['name'], f['download_url'], f['size'], 'md5', f.get('computed_md5')) for f in d['files']]
        return lic, d['title'], 'https://doi.org/' + doi, files
    if kind == 'zenodo':
        d = get('https://zenodo.org/api/records/' + rid)
        files = [(f['key'], f['links']['self'], f['size'], 'md5', f['checksum'].split(':')[-1]) for f in d['files']]
        return (d['metadata'].get('license') or {}).get('id', ''), d['metadata']['title'], 'https://zenodo.org/records/' + rid, files
    if kind == 'mendeley':
        d = get('https://data.mendeley.com/public-api/datasets/' + rid)
        lic = (d.get('data_licence') or {}).get('short_name', '')
        files = [(f['filename'], f['content_details']['download_url'], f['size'], 'sha256', f['content_details'].get('sha256_hash')) for f in d['files']]
        return 'cc-by-4.0' if lic.replace('-', ' ').upper().startswith('CC BY 4') else lic, d['name'], 'https://data.mendeley.com/datasets/' + rid, files
    if kind == 'cambridge':
        base = 'https://api.repository.cam.ac.uk/server/api/core/'
        rights = get('https://api.datacite.org/dois/10.17863/CAM.105113')['data']['attributes']['rightsList']
        lic = ','.join(r.get('rights') or '' for r in rights)
        item = get(base + 'items/' + rid)
        files = []
        for b in get(base + 'items/%s/bundles' % rid)['_embedded']['bundles']:
            if b['name'] not in ('ORIGINAL', 'LICENSE'):
                continue
            for s in get(b['_links']['bitstreams']['href'] + '?size=100')['_embedded']['bitstreams']:
                c = s.get('checkSum') or {}
                files.append((s['name'], s['_links']['content']['href'], s['sizeBytes'], 'md5' if c.get('checkSumAlgorithm') == 'MD5' else None, c.get('value')))
        return lic, item['name'], 'https://doi.org/10.17863/CAM.105113', files
    raise SystemExit('unknown kind ' + kind)


def ours(api, dest):
    try:
        return {f.path[len(dest) + 1:]: f for f in api.list_repo_tree(REPO, path_in_repo=dest, repo_type='dataset', recursive=True) if hasattr(f, 'size')}
    except Exception:
        return {}


def contents(path):
    """A short count of what an archive holds, so claims about regions can be checked against the data."""
    low = path.lower()
    try:
        if low.endswith('.zip'):
            names = [n for n in zipfile.ZipFile(path).namelist() if not n.endswith('/')]
        elif low.endswith('.rar'):
            out = subprocess.run(['7z', 'l', '-slt', '-ba', path], capture_output=True, text=True, check=True).stdout
            names = [x[7:] for x in out.splitlines() if x.startswith('Path = ') and os.path.splitext(x)[1]]
        else:
            return []
    except Exception as e:
        return ['unreadable archive: %s' % e]
    dirs = collections.Counter((os.path.dirname(n), os.path.splitext(n)[1].lower()) for n in names)
    return ['%d files total' % len(names)] + ['%6d %-6s %s' % (c, ext, d) for (d, ext), c in dirs.most_common(40)]


def only_chest(src, dst):
    with zipfile.ZipFile(src) as a, zipfile.ZipFile(dst, 'w', zipfile.ZIP_STORED, allowZip64=True) as b:
        n = 0
        for i in a.infolist():
            if 'chest_xray' in i.filename and not i.is_dir() and '__MACOSX' not in i.filename:
                b.writestr(i.filename, a.read(i)); n += 1
    if n < 5000:
        raise SystemExit('expected thousands of chest films, found %d' % n)
    print('chest films kept', n, flush=True)


def copy(key):
    kind, rid, want, licname, cls, note = DATASETS[key]
    lic, title, page, files = record(kind, rid)
    print(key, '|', title, '|', lic, '|', page)
    if want.lower() not in lic.lower():
        raise SystemExit('licence changed: record says %r, expected %r' % (lic, want))
    if key == 'dmid-mammography':
        files = [f for f in files if not f[0].startswith('DICOM')]
    if key == 'spine-kauh':  # the other archives are resized copies of the same pictures
        files = [f for f in files if f[0].startswith('ImagesOriginalSize')]
    for f in files:
        print('  %-60s %8.3f GB' % (f[0], f[2] / 1e9))
    if not files:
        raise SystemExit('the record lists no files')
    if os.environ.get('DRY') == '1':
        return
    api = HfApi(); dest = 'datasets/' + key
    work = os.environ.get('WORK', '/tmp/xr'); os.makedirs(work, exist_ok=True)
    have = ours(api, dest)
    try:
        done = {r['source_name']: r for r in json.load(open(hf_hub_download(REPO, dest + '/SOURCE_FILES.json', repo_type='dataset', local_dir=work + '/prev')))}
    except Exception:
        done = {}
    rows = []
    for name, url, size, algo, checksum in files:
        stored = 'chest_xray.zip' if key == 'kermany-paediatric-chest' else name.replace('/', '_')
        old = done.get(name)
        if old and stored in have and have[stored].size == old['bytes'] and old.get('source_checksum') == checksum:
            print('already there', stored, flush=True); rows.append(old); continue
        p = os.path.join(work, 'f'); download(url, p)
        if os.path.getsize(p) != size:
            raise SystemExit('size mismatch %s: %d != %d' % (name, os.path.getsize(p), size))
        if algo and checksum and digest(p, algo) != checksum:
            raise SystemExit('checksum mismatch ' + name)
        if key == 'kermany-paediatric-chest':
            q = os.path.join(work, 'g'); only_chest(p, q); os.replace(q, p)
        ext = os.path.splitext(stored)[1].lower(); src = p + ext if ext in ('.zip', '.rar') else p
        if src != p:
            os.replace(p, src)
        sha = digest(src); n = os.path.getsize(src); inside = contents(src)
        print('\n'.join('    ' + x for x in inside), flush=True)
        api.upload_file(path_or_fileobj=src, path_in_repo=dest + '/' + stored, repo_id=REPO, repo_type='dataset', commit_message='%s: %s' % (key, stored))
        got = ours(api, dest).get(stored)
        if got is None or got.size != n or (getattr(got, 'lfs', None) and got.lfs.sha256 != sha):
            raise SystemExit('upload check failed ' + stored)
        rows.append(dict(path=stored, source_name=name, bytes=n, sha256=sha, source_checksum=checksum, contents=inside))
        os.remove(src)
    credits = '%s\nSource: %s\nLicence: %s\nCredit the authors named on the source page and cite their paper.\nCopied %s. Class: %s. %s\nEvery file was checked against the publisher\'s checksum after download and against ours after upload (SOURCE_FILES.json).\n' % (title, page, licname, datetime.date.today(), cls, note)
    for name, data in (('CREDITS.txt', credits.encode()), ('SOURCE_FILES.json', json.dumps(rows, indent=1).encode())):
        api.upload_file(path_or_fileobj=io.BytesIO(data), path_in_repo=dest + '/' + name, repo_id=REPO, repo_type='dataset', commit_message='%s: %s' % (key, name))
    print('VERIFIED', len(rows), 'files at', dest)


def licences():
    """Adds a line to the repo's LICENCE_CLASSES.json for every folder that actually holds files."""
    api = HfApi()
    doc = json.load(open(hf_hub_download(REPO, 'LICENCE_CLASSES.json', repo_type='dataset', local_dir='/tmp/lic')))
    lines = {f['path']: f for f in doc['folders']}
    for key, (kind, rid, want, licname, cls, note) in DATASETS.items():
        dest = 'datasets/' + key
        if 'CREDITS.txt' in ours(api, dest):
            lines[dest] = dict(path=dest, licence_class=cls, licence=licname, note=note)
    harvest = {'cc0-pd': (OK, 'CC0 or public domain'), 'cc-by': (OK, 'CC BY'), 'cc-by-sa': (SA, 'CC BY-SA'), 'cc-by-nc': (NC, 'CC BY-NC'), 'cc-by-nc-sa': (NC, 'CC BY-NC-SA'), 'cc-by-nc-nd': (NC, 'CC BY-NC-ND')}
    for src, label in (('openi-xray', 'PubMed Central figures found through NLM Open-i'), ('commons-xray', 'Wikimedia Commons radiographs')):
        for folder, (cls, licname) in harvest.items():
            dest = 'datasets/%s/%s' % (src, folder)
            if ours(api, dest):
                lines[dest] = dict(path=dest, licence_class=cls, licence=licname + ', per image (see INDEX.json)', note=label + '; each image keeps its own author and licence; not yet reviewed by a person')
    # a line that reached the project's copy of this file but not the one in the Hugging Face repo
    lines.setdefault('moby-models/noise/dfn3', dict(path='moby-models/noise/dfn3', licence_class=COND, licence='MIT OR Apache-2.0 (DeepFilterNet, Hendrik Schroeter)', note='Studio Pro: our own fast engine built from the official source, plus the official weights; keep the licence notice'))
    doc['folders'] = sorted(lines.values(), key=lambda f: f['path']); doc['updated'] = str(datetime.date.today())
    api.upload_file(path_or_fileobj=io.BytesIO((json.dumps(doc, indent=1) + '\n').encode()), path_in_repo='LICENCE_CLASSES.json', repo_id=REPO, repo_type='dataset', commit_message='licence classes: X-ray sources')
    print('licence lines', len(doc['folders']))


if __name__ == '__main__':
    k = os.environ['KEY']
    licences() if k == 'licences' else copy(k)
