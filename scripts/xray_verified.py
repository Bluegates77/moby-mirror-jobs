"""Copies X-ray datasets that were checked by medical professionals into our Hugging Face repo, one per run.

Env: KEY (a name in SETS, or 'licences' or 'index'), HF_TOKEN, optional DRY=1 (check the licence and list the files only),
WORK (scratch folder).

Every entry records who checked the labels (as the publisher states it) and whether it holds normal films. The licence
is read again from the source before anything is copied and a mismatch stops the run. Files are checked against the
publisher's checksum or size after download and against ours after upload. A failed run can be started again: files
already on our side are skipped."""
import collections, concurrent.futures as cf, datetime, hashlib, io, json, os, re, shutil, subprocess, sys, tarfile, time
import urllib.parse, urllib.request, zipfile
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from xray_mirror import REPO, UA, OK, COND, SA, NC, get, download, digest, record, ours, contents

CCBY = 'CC BY 4.0'


def S(kind, ref, lic, cls, who, normal, what, **kw):
    return dict(kind=kind, ref=ref, lic=lic, cls=cls, who=who, normal=normal, what=what, **kw)


RSNA_S3 = 'https://s3.amazonaws.com/east1.public.rsna.org/AI/'
SETS = {
    # chest
    'rsna-pneumonia': S('direct', [RSNA_S3 + '2018/pneumonia-challenge-' + x for x in (
        'dataset-adjudicated-kaggle_2018.zip', 'annotations-adjudicated-kaggle_2018.json', 'dataset-mappings_2018.json')],
        'RSNA terms: commercial or non-commercial use with attribution', COND,
        'thoracic radiologists (RSNA and Society of Thoracic Radiology)', True, 'chest radiographs: normal, lung opacity (pneumonia), other abnormality',
        terms='https://www.rsna.org/-/media/files/rsna/education/ai-resources-and-training/ai-image-challenge/pneumonia-detection-challenge-terms-of-use-and-attribution.pdf',
        terms_must='commercial or non-commercial'),
    # ChestX-Det (a Hugging Face copy) is left out on purpose: its copy's masks do not line up with its pictures
    # (films marked as having nothing show effusions and tubes), so its labels cannot be trusted.
    'nih-radiologist-boxes': S('nihboxes', 'datasets/nih-chestxray14', 'NIH: no restrictions, attribution', COND,
        'a board-certified radiologist drew the boxes (NIH BBox_List_2017)', False, 'NIH chest radiographs that carry a radiologist-drawn box'),
    'tbx11k': S('gdrive', '1r-oNYTPiPCOUzSjChjCIYTdkjBTugqxR', CCBY, OK,
        'two radiologists (5-10 and over 10 years) for every tuberculosis film; labels confirmed against clinical diagnosis', True,
        'chest radiographs: healthy, active and latent tuberculosis, sick but not tuberculosis. The Montgomery, Shenzhen, DA and DB pictures the archive also carries are removed (their owners forbid sharing)',
        page='https://mmcheng.net/tb/', page_must='Creative Commons Attribution 4.0', drop=r'(^|/)(extra|MontgomerySet|ChinaSet[^/]*|Shenzhen[^/]*|DA|DB|da|db|mc|shenzhen|montgomery)(/|$)|MCUCXR|CHNCXR'),
    'ptx-498': S('zenodo', '4108310', CCBY, OK, 'two senior radiologists', False, 'pneumothorax chest radiographs with outlines'),
    'chestdr': S('figshare', '22302775', 'CC0', OK, 'radiology resident with the reports, every film confirmed by a senior radiologist', True, 'chest radiographs, 19 common diseases', want='cc0'),
    'taix-ray': S('hfrepo', 'TLAIM/TAIX-Ray', CCBY, OK, 'radiologists, structured report written when the film was taken (University Hospital Aachen)', True,
        'bedside chest radiographs, 512 px: heart size, congestion, effusion, opacity, atelectasis', need_tag='license:cc-by-4.0', only=r'^(data/|README)'),
    'naija-cxr': S('zenodo', '21781841', CCBY, NC, 'radiologists (annotations and reports)', True,
        'Nigerian chest radiographs. The record says CC BY 4.0 but the description says non-commercial research and education only; treated as the stricter'),
    'bdcxr-3257': S('figshare', '32086362', CCBY, OK, 'two expert clinicians, independently', True, 'paediatric chest radiographs, pneumonia'),
    'rsua-cxr': S('mendeley', '2jg8vfdmpm', CCBY, OK, 'radiologists (only the Validated folder is copied)', False, 'chest radiographs, pneumonia and COVID', keep=r'Validated'),
    'haggstrom-normals': S('commons', 'Häggström', 'CC0 1.0', OK, 'Mikael Häggström, physician, who publishes them as normal examples', True, 'normal radiographs of single body parts'),
    # abdomen
    'nec-xpert': S('zenodo', '20621796', CCBY, OK, 'paediatric radiologists, surgeons and neonatologists (consensus reference)', True, 'neonatal abdominal radiographs, necrotising enterocolitis and not'),
    # neck and spine
    'csxa-cervical': S('sciencedb', ('10.57760/sciencedb.15391', '8e3b3d5e60a348ba961e19d48b881c90'), CCBY, OK, 'four spine surgeons with senior review', True, 'lateral cervical spine radiographs with 23 keypoints'),
    # pelvis
    'pelvixnet-pxr150': S('figshare', '17185814', CCBY, OK, 'physicians (reader study, Nature Communications 2021)', True, 'pelvic radiographs after trauma'),
    # arm and hand
    'mfxr-monteggia': S('figshare', '30335941', CCBY, OK, 'board-certified orthopaedic surgeons', True, 'forearm and elbow radiographs: Monteggia fractures, other fractures, normal'),
    'pediurf': S('figshare', '29998954', CCBY, OK, 'experienced radiologists', False, 'paediatric ulna and radius fractures'),
    'pediahand-fx': S('figshare', '35134354', CCBY, OK, 'physicians (fracture regions)', True, 'paediatric hand radiographs, with and without fracture', skip=r'DEIM'),
    'bone-age-rsna': S('direct', [RSNA_S3 + '2017/' + x for x in ('Bone+Age+Training+Set.zip', 'Bone+Age+Training+Set+Annotations.zip', 'Bone+Age+Validation+Set.zip')],
        'RSNA terms: academic, educational and other non-commercial use with attribution', NC, 'radiologists (skeletal age from reports and review)', True, 'children\'s hand radiographs with skeletal age',
        terms='https://www.rsna.org/-/media/files/rsna/education/ai-resources-and-training/ai-image-challenge/rsna-2017-ai-challenge-terms-of-use-and-attribution_final.pdf', terms_must='non-commercial'),
    # leg and foot
    'knee-netrokona': S('mendeley', 't7brpb3d6j', CCBY, OK, 'the hospital\'s physicians', True, 'knee radiographs, normal and osteoarthritis'),
    'fracture-multiclass': S('mendeley', 'czvd3sdymh', CCBY, OK, 'radiologists and medical professionals', True, 'bone radiographs: normal, simple and major fracture (only original films, no augmented copies)', unaug=True),
    'hvangleest-foot': S('sciencedb', ('10.57760/sciencedb.19819', '85e73c3b2f9141138d9885732030f624'), CCBY, OK, 'four orthopaedic doctors', True, 'foot radiographs, hallux valgus angles'),
    'hallux-sesamoid': S('mendeley', 'ntpc2m29gx', CCBY, OK, 'three orthopaedic surgeons', True, 'foot radiographs, sesamoid position'),
    'flatfoot-radiographs': S('figshare', '1446676', CCBY, OK, 'two senior musculoskeletal radiologists (keypoints)', True, 'foot radiographs, flatfoot measurement'),
    # heart and vessels
    'cadica': S('mendeley', 'p9bpx9ctcv', CCBY, OK, 'a team of cardiologists', True, 'invasive coronary angiograms, lesions and lesion-free'),
    'coronary-stenosis-kemerovo': S('mendeley', 'ydrm75xywg', CCBY, OK, 'interventional cardiologist who performed the study', False, 'coronary angiograms with stenosis boxes'),
    'fedstenonet': S('zenodo', '17264585', CCBY, OK, 'three expert clinicians', False, 'coronary angiograms with stenosis regions'),
    'angiocad': S('zenodo', '15826855', CCBY, OK, 'expert annotators (artery-level stenosis grades)', True, 'coronary angiogram frames, 413 patients'),
    # teeth and jaws
    'child-dental-panoramic': S('figshare', '21621705', 'CC0', OK, 'dentists (seven took part)', True, 'children\'s panoramic radiographs, caries and disease', want='cc0'),
    'molar48-opg': S('zenodo', '24688561', CCBY, OK, 'two dental specialists', True, 'panoramic radiographs, lower molars'),
    'periapical-lesions': S('zenodo', '13772917', CCBY, OK, 'five dental specialists', True, 'periapical radiographs, with and without lesion'),
    'dentiro': S('figshare', '32086377', CCBY, OK, 'experienced dental practitioners, by consensus', True, 'single-tooth intraoral radiographs'),
    'baskent-panoramic': S('figshare', '32846093', CCBY, OK, 'annotated under the supervision of two experienced dentists', True, 'panoramic radiographs, six classes'),
    'multiclinic-panoramic': S('mendeley', '24wytrvtcz', 'CC0 1.0', OK, 'a dentist, second clinician on a fifth', True, 'panoramic radiographs, six conditions and none', want='cc0'),
    'caries-opg': S('mendeley', 'khjmx8dyn6', CCBY, OK, 'three dental professionals by consensus', True, 'panoramic radiographs, caries'),
    'bitewing-caries': S('mendeley', '4fbdxs7s7w', 'CC BY NC 3.0', NC, 'eight dentists', True, 'bitewing radiographs, caries', want='cc by nc'),
    'third-molar': S('mendeley', 'ckt876jzr6', CCBY, OK, 'expert annotators', True, 'panoramic radiographs, third molar impaction'),
    'dental-restorations': S('mendeley', 't6v3thrkrc', CCBY, OK, 'clinicians', True, 'panoramic radiographs, restorations and prostheses'),
    'apicoectomy-opg': S('mendeley', '9d8mcyp284', CCBY, OK, 'an endodontist', True, 'panoramic radiographs, need for apicoectomy'),
    'teeth-segmentation': S('mendeley', 'jrz4nj82zv', CCBY, OK, 'annotated under the supervision of a dental expert', True, 'panoramic radiographs, teeth outlined'),
    'pai-segscore': S('zenodo', '21849016', CCBY, OK, 'an endodontist verified the periapical index', True, 'periapical radiographs, periapical index'),
    'periapical-ankara': S('zenodo', '18824282', CCBY, OK, 'expert clinicians', True, 'periapical radiographs, with and without lesion'),
    # breast
    'cdd-cesm': S('faspex', 'https://www.cancerimagingarchive.net/collection/cdd-cesm/', CCBY, OK, 'radiologists (reports and hand-drawn outlines)', True, 'contrast-enhanced spectral mammograms', page_must='CC BY 4.0'),
    'cmmd': S('nbia', 'CMMD', CCBY, OK, 'biopsy-confirmed by pathology', False, 'mammograms, benign and malignant',
        extra=['https://www.cancerimagingarchive.net/collection/cmmd/']),
    'cbis-ddsm': S('nbia', 'CBIS-DDSM', 'CC BY 3.0', OK, 'curated by a trained mammographer, pathology verified, radiologist outlines', False, 'scanned film mammograms, masses and calcifications',
        extra=['https://www.cancerimagingarchive.net/collection/cbis-ddsm/']),
    'mammo-mx': S('zenodo', '17740026', CCBY, OK, 'radiologists (BI-RADS)', True, 'screening mammograms by BI-RADS category'),
    'mammogram-polokwane': S('mendeley', '88vzgys5vg', CCBY, OK, 'a panel of radiologists and specialists, from biopsy records', False, 'mammograms, benign and malignant (originals only)', unaug=True),
    'mammogram-mastery': S('mendeley', 'fvjhtskg93', CCBY, OK, 'specialist clinicians', True, 'mammograms, cancer and not (originals only)', unaug=True),
    'aisslab-mammography': S('mendeley', 'zp8yfhvndv', CCBY, OK, 'experts of the diagnostic centre (BI-RADS)', True, 'mammograms, normal, benign, malignant'),
}


def say(*a):
    print(*a, flush=True)


def page(url):
    for i in range(5):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read()
        except Exception as e:
            err = e; time.sleep(15 * (i + 1))
    raise SystemExit('cannot read %s: %s' % (url, err))


def push(api, key, src, stored, rows, **info):
    push_many(api, key, [(src, stored, info)], rows)


def push_many(api, key, batch, rows):
    """One commit for a batch of files and the file list (Hugging Face allows 128 commits an hour), then check ours."""
    dest = 'datasets/' + key
    new = []
    for src, stored, info in batch:
        inside = contents(src)
        say(stored, '\n'.join('    ' + x for x in inside[:12]))
        new.append(dict(path=stored, bytes=os.path.getsize(src), sha256=digest(src), contents=inside, **info))
    names = {r['path'] for r in new}
    rows[:] = [r for r in rows if r['path'] not in names] + new
    listing = json.dumps(rows, indent=1).encode()
    for i in range(8):
        ops = [CommitOperationAdd(path_in_repo=dest + '/' + stored, path_or_fileobj=src) for src, stored, _ in batch]
        ops.append(CommitOperationAdd(path_in_repo=dest + '/SOURCE_FILES.json', path_or_fileobj=listing))
        try:
            api.create_commit(repo_id=REPO, repo_type='dataset', operations=ops, commit_message='%s: %s' % (key, ', '.join(sorted(names))[:80]))
            break
        except Exception as e:
            say('upload retry', i + 1, str(e)[:300])
            time.sleep(900 if '429' in str(e) else 120 * (i + 1))
    have = ours(api, dest)
    for r in new:
        got = have.get(r['path'])
        if got is None or got.size != r['bytes'] or (getattr(got, 'lfs', None) and got.lfs.sha256 != r['sha256']):
            raise SystemExit('upload check failed ' + r['path'])
    for src, _, _ in batch:
        os.remove(src)


def previous(api, key, work):
    try:
        return json.load(open(hf_hub_download(REPO, 'datasets/%s/SOURCE_FILES.json' % key, repo_type='dataset', local_dir=work + '/prev')))
    except Exception:
        return []


def credits(api, key, e, src):
    text = ('%s\nSource: %s\nLicence: %s\nWho checked the labels: %s\nNormal films included: %s\nCredit the authors named on the source page and cite their paper.\n'
            'Copied %s. Class: %s.\nChecked after download against the publisher and after upload against ours (SOURCE_FILES.json).\n'
            % (e['what'], src, e['lic'], e['who'], 'yes' if e['normal'] else 'no', datetime.date.today(), e['cls']))
    api.upload_file(path_or_fileobj=io.BytesIO(text.encode()), path_in_repo='datasets/%s/CREDITS.txt' % key, repo_id=REPO, repo_type='dataset', commit_message=key + ': credits')


def zip_up(folder, out, drop=None):
    n = 0
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED, allowZip64=True) as z:
        for root, _, names in os.walk(folder):
            for name in sorted(names):
                p = os.path.join(root, name); rel = os.path.relpath(p, folder)
                if drop and re.search(drop, rel):
                    continue
                z.write(p, rel); n += 1
    return n


def wanted(e, name):
    if e.get('keep') and not re.search(e['keep'], name):
        return False
    if e.get('skip') and re.search(e['skip'], name):
        return False
    return True


def licence_ok(e, stated):
    want = e.get('want') or e['lic'].lower().replace('cc by ', 'cc-by-')
    norm = stated.lower().replace('-', ' ')
    if want.lower().replace('-', ' ') not in norm:
        raise SystemExit('licence changed: source says %r, expected %r' % (stated, e['lic']))


def mendeley_paths(rid):
    d = get('https://data.mendeley.com/public-api/datasets/' + rid)
    folders = get('https://data.mendeley.com/public-api/datasets/%s/folders/%s' % (rid, d.get('version', 1)))
    by = {f['id']: f for f in folders}

    def path(fid):
        parts = []
        while fid in by:
            parts.append(by[fid]['name']); fid = by[fid].get('parent_id')
        return '/'.join(reversed(parts))
    out = []
    for f in d['files']:
        c = f['content_details']
        folder = path(f.get('folder_id'))
        out.append((folder + '/' + f['filename'] if folder else f['filename'], c['download_url'], f['size'], c.get('sha256_hash'), f['id']))
    return (d.get('data_licence') or {}).get('short_name', ''), d['name'], out


AUG = r'(?i)(^|/)[^/]*augment[^/]*(/|$)|(^|/)aug_[^/]*$'


def unaugmented_zip(src, out):
    """Rewrites a publisher zip without the machine-made copies of the pictures."""
    kept = 0
    with zipfile.ZipFile(src) as a, zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED, allowZip64=True) as b:
        for i in a.infolist():
            if not i.is_dir() and not re.search(AUG, i.filename) and '__MACOSX' not in i.filename:
                b.writestr(i.filename, a.read(i)); kept += 1
    if not kept:
        raise SystemExit('nothing left after leaving out augmented copies')
    say('originals kept:', kept)


def many_files(api, key, items, work, rows, label, most=None):
    """Thousands of small files: download them side by side and upload a few big zips."""
    have = {r['part']: r for r in rows if 'part' in r}
    stored = ours(api, 'datasets/' + key)
    size, parts, cur = 0, [], []
    for it in sorted(items, key=lambda x: x[0]):
        cur.append(it); size += it[2]
        if size > 4e9 or (most and len(cur) >= most):
            parts.append(cur); cur, size = [], 0
    if cur:
        parts.append(cur)
    for n, part in enumerate(parts):
        name = '%s-part%03d.zip' % (label, n)
        sig = hashlib.sha256('\n'.join('%s %d' % (i[0], i[2]) for i in part).encode()).hexdigest()
        if n in have and have[n].get('signature') == sig and name in stored and stored[name].size == have[n]['bytes']:
            say('already there', name); continue
        folder = os.path.join(work, 'many'); shutil.rmtree(folder, ignore_errors=True)

        def one(it):
            path, url, sz = it[0], it[1], it[2]
            p = os.path.join(folder, path.lstrip('/').replace('..', '_'))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            download(url, p)
            if sz and os.path.getsize(p) != sz:
                raise SystemExit('size mismatch ' + path)
            if len(it) > 3 and it[3] and digest(p) != it[3]:
                raise SystemExit('checksum mismatch ' + path)
        with cf.ThreadPoolExecutor(8) as ex:
            list(ex.map(one, part))
        out = os.path.join(work, name)
        count = zip_up(folder, out)
        if count != len(part):
            raise SystemExit('expected %d files in %s, got %d' % (len(part), name, count))
        shutil.rmtree(folder)
        rows[:] = [r for r in rows if r.get('part') != n]
        push(api, key, out, name, rows, part=n, signature=sig, files=count)


def many_named(api, key, found, work, rows, named, size=1000):
    """Files whose names are known only from the reply: fetched two at a time and uploaded every `size` files, so a run stopped by the time limit keeps what it did."""
    urls = sorted(found)
    stored = ours(api, 'datasets/' + key)
    have = {r['part']: r for r in rows if 'part' in r}
    for n, start in enumerate(range(0, len(urls), size)):
        part = urls[start:start + size]
        name = '%s-part%03d.zip' % (key, n)
        sig = hashlib.sha256('\n'.join('%s %d' % (u, found[u]) for u in part).encode()).hexdigest()
        if n in have and have[n].get('signature') == sig and name in stored and stored[name].size == have[n]['bytes']:
            say('already there', name); continue
        folder = os.path.join(work, 'named'); shutil.rmtree(folder, ignore_errors=True)
        inner = os.path.join(folder, 'part%03d' % n); os.makedirs(inner)   # its own folder, so equal names in two parts do not overwrite each other when unpacked

        def one(u):
            tmp = os.path.join(inner, '.' + u.rsplit('=', 1)[1])
            for i in range(5):   # a cut-off transfer is tried again, not given up on
                header = download(u, tmp)
                got = os.path.getsize(tmp)
                if got == found[u]:
                    return named(header, u), tmp
                say('  wrong size', got, 'for', found[u], 'try', i + 1)
                time.sleep(30 * (i + 1))
            raise SystemExit('wrong size %s' % u)
        seen = collections.Counter()
        with cf.ThreadPoolExecutor(2) as ex:
            for i, (nm, tmp) in enumerate(ex.map(one, part)):
                seen[nm] += 1
                stem, ext = os.path.splitext(nm)
                os.replace(tmp, os.path.join(inner, nm if seen[nm] == 1 else '%s~%d%s' % (stem, seen[nm], ext)))
                if i % 500 == 0:
                    say('  fetched', start + i + 1, 'of', len(urls))
        out = os.path.join(work, name)
        count = zip_up(folder, out)
        if count != len(part):
            raise SystemExit('expected %d files in %s, got %d' % (len(part), name, count))
        shutil.rmtree(folder)
        rows[:] = [r for r in rows if r.get('part') != n]
        push(api, key, out, name, rows, part=n, signature=sig, files=count)


def one_file(api, key, e, work, rows, name, url, size, algo, checksum):
    stored = name.replace('/', '_')
    stored_now = ours(api, 'datasets/' + key)
    for r in rows:
        if r.get('source_name') == name and r['path'] in stored_now and stored_now[r['path']].size == r['bytes'] and r.get('source_checksum') == checksum:
            say('already there', stored); return
    p = os.path.join(work, 'f'); download(url, p)
    if size and os.path.getsize(p) != size:
        raise SystemExit('size mismatch %s: %d != %d' % (name, os.path.getsize(p), size))
    if algo and checksum and digest(p, algo) != checksum:
        raise SystemExit('checksum mismatch ' + name)
    ext = os.path.splitext(stored)[1].lower(); src = p + ext if ext in ('.zip', '.rar') else p
    if src != p:
        os.replace(p, src)
    if e.get('unaug') and ext == '.zip':
        q = os.path.join(work, 'g.zip'); unaugmented_zip(src, q); os.replace(q, src)
    rows[:] = [r for r in rows if r.get('source_name') != name]
    push(api, key, src, stored, rows, source_name=name, source_checksum=checksum)


def copy(key):
    e = SETS[key]; kind = e['kind']; ref = e['ref']
    dry = os.environ.get('DRY') == '1'
    api = HfApi()
    work = os.environ.get('WORK', '/tmp/xr'); os.makedirs(work, exist_ok=True)
    rows = [] if dry else previous(api, key, work)
    say(key, '|', e['what'], '|', e['lic'], '| checked by:', e['who'])

    if kind in ('figshare', 'zenodo'):
        lic, title, src, files = record(kind, ref)
        if kind == 'zenodo' and e['lic'] == CCBY and lic == 'cc-by-4.0':
            lic = 'CC BY 4.0'
        licence_ok(e, lic)
        files = [f for f in files if wanted(e, f[0])]
        for f in files:
            say('  %-60s %8.3f GB' % (f[0], f[2] / 1e9))
        if not files:
            raise SystemExit('the record lists no files')
        if not dry:
            for f in files:
                one_file(api, key, e, work, rows, *f)

    elif kind == 'mendeley':
        lic, title, files = mendeley_paths(ref)
        src = 'https://data.mendeley.com/datasets/' + ref
        licence_ok(e, lic)
        files = [f for f in files if wanted(e, f[0]) and not (e.get('unaug') and re.search(AUG, f[0]))]
        say(len(files), 'files', round(sum(f[2] for f in files) / 1e9, 3), 'GB')
        if not files:
            raise SystemExit('nothing to copy')
        if not dry:
            if len(files) > 12:
                many_files(api, key, files, work, rows, key)
            else:
                for f in files:
                    one_file(api, key, e, work, rows, f[0], f[1], f[2], 'sha256', f[3])

    elif kind == 'direct':
        src = ref[0]
        terms = os.path.join(work, 'terms.pdf'); download(e['terms'], terms)
        text = subprocess.run(['pdftotext', terms, '-'], capture_output=True, text=True, check=True).stdout
        if e['terms_must'] not in ' '.join(text.split()):
            raise SystemExit('the terms no longer say %r' % e['terms_must'])
        files = []
        for u in ref:
            h = urllib.request.urlopen(urllib.request.Request(u, headers=UA, method='HEAD'), timeout=90).headers
            name = urllib.parse.unquote_plus(u.rsplit('/', 1)[1])
            files.append((name, u, int(h['Content-Length']), None, h.get('ETag', '').strip('"')))
            say('  %-60s %8.3f GB' % (name, files[-1][2] / 1e9))
        if not dry:
            for f in files:
                one_file(api, key, e, work, rows, *f)
            api.upload_file(path_or_fileobj=terms, path_in_repo='datasets/%s/TERMS.pdf' % key, repo_id=REPO, repo_type='dataset', commit_message=key + ': terms')

    elif kind == 'hfrepo':
        src = 'https://huggingface.co/datasets/' + ref
        info = api.dataset_info(ref, files_metadata=True)
        if e.get('need_tag') and e['need_tag'] not in (info.tags or []):
            raise SystemExit('licence tag is gone: %r' % info.tags)
        files = [s for s in info.siblings if re.search(e.get('only', r'.'), s.rfilename) and not s.rfilename.startswith('.')]
        say(len(files), 'files', round(sum(s.size or 0 for s in files) / 1e9, 2), 'GB, source revision', info.sha)
        if not dry:
            done = ours(api, 'datasets/' + key)
            batch, size = [], 0
            for f in files:
                stored = f.rfilename.replace('/', '_')
                if stored in done and done[stored].size == f.size:
                    say('already there', stored); continue
                p = hf_hub_download(ref, f.rfilename, repo_type='dataset', revision=info.sha, local_dir=work + '/hf')
                if os.path.getsize(p) != f.size or (f.lfs and digest(p) != f.lfs.sha256):
                    raise SystemExit('source check failed ' + f.rfilename)
                batch.append((p, stored, dict(source_name=f.rfilename, source_revision=info.sha))); size += f.size
                if size > 8e9:
                    push_many(api, key, batch, rows); batch, size = [], 0
            if batch:
                push_many(api, key, batch, rows)

    elif kind == 'sciencedb':
        doi, ds = ref
        rights = get('https://api.datacite.org/dois/' + doi)['data']['attributes'].get('rightsList', [])
        licence_ok(e, ','.join(r.get('rightsIdentifier') or r.get('rights') or '' for r in rights))
        src = 'https://doi.org/' + doi
        html = page('https://www.scidb.cn/en/detail?dataSetId=' + ds).decode('utf-8', 'replace')
        found = dict((u, int(n)) for n, u in re.findall(r'"contentSize":"(\d+) B","contentUrl":"(https://china\.scidb\.cn/download\?fileId=[a-f0-9]+)', html))
        if not found:
            raise SystemExit('no files listed on the page')

        def named(header, u):
            m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)', header or '')
            return (urllib.parse.unquote(m.group(1)) if m else u.rsplit('=', 1)[1]).replace('/', '_').replace('..', '_')

        def name_of(u):
            for i in range(6):
                try:
                    r = urllib.request.urlopen(urllib.request.Request(u, headers=dict(UA, Range='bytes=0-0')), timeout=90)
                    m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)', r.headers.get('Content-Disposition', ''))
                    return urllib.parse.unquote(m.group(1)) if m else u.rsplit('=', 1)[1]
                except Exception as err:
                    last = err; time.sleep(10 * (i + 1))
            raise SystemExit('cannot name %s: %s' % (u, last))
        say(len(found), 'files', round(sum(found.values()) / 1e9, 3), 'GB')
        if not dry and len(found) > 500:   # naming first asks the host for every file twice, which it refuses: take each once, two at a time, and name it from the reply
            many_named(api, key, found, work, rows, named)
        elif not dry:
            urls = sorted(found)
            with cf.ThreadPoolExecutor(8) as ex:
                names = list(ex.map(name_of, urls))
            seen = collections.Counter()
            items = []
            for u, n in zip(urls, names):
                seen[n] += 1
                stem, ext = os.path.splitext(n)
                items.append((n if seen[n] == 1 else '%s~%d%s' % (stem, seen[n], ext), u, found[u]))
            if len(items) > 12:
                many_files(api, key, items, work, rows, key, most=1000 if key == 'hvangleest-foot' else None)   # this host is slow: small parts, so a stopped run keeps what it did
            else:
                for n, u, sz in items:
                    one_file(api, key, e, work, rows, n, u, sz, None, str(sz))

    elif kind == 'gdrive':
        src = e['page']
        if e['page_must'] not in ' '.join(re.sub(r'<[^>]+>', ' ', page(e['page']).decode('utf-8', 'replace')).split()):
            raise SystemExit('the page no longer states the licence')
        if not dry:
            raw = os.path.join(work, 'gd.zip')
            if subprocess.run(['gdown', ref, '-O', raw]).returncode or not zipfile.is_zipfile(raw):  # gdown gives up on a busy file: the direct address often still works
                download('https://drive.usercontent.google.com/download?export=download&confirm=t&id=' + ref, raw)
            if not zipfile.is_zipfile(raw):
                raise SystemExit('Google Drive did not give the file (download quota); run again later')
            out = os.path.join(work, key + '.zip'); kept = dropped = 0
            with zipfile.ZipFile(raw) as a, zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED, allowZip64=True) as b:
                for i in a.infolist():
                    if i.is_dir() or '__MACOSX' in i.filename:
                        continue
                    if re.search(e['drop'], i.filename):
                        dropped += 1; continue
                    b.writestr(i.filename, a.read(i)); kept += 1
            say('kept', kept, 'left out', dropped)
            if kept < 11000 or not dropped:
                raise SystemExit('the archive is not laid out as expected; nothing uploaded')
            os.remove(raw)
            rows[:] = []
            push(api, key, out, key + '.zip', rows, files=kept, left_out=dropped)

    elif kind == 'nbia':
        src = e['extra'][0]
        base = 'https://services.cancerimagingarchive.net/nbia-api/services/v1/'
        series = get(base + 'getSeries?Collection=' + ref)
        want = 'Attribution 4.0' if e['lic'] == CCBY else 'Attribution 3.0'
        bad = [s for s in series if want not in (s.get('LicenseName') or '')]
        if bad:
            raise SystemExit('%d series state another licence: %r' % (len(bad), bad[0].get('LicenseName')))
        series.sort(key=lambda s: s['SeriesInstanceUID'])
        total = sum(float(s.get('FileSize', 0)) for s in series)
        say(len(series), 'series', sum(int(s.get('ImageCount', 0)) for s in series), 'images', round(total / 1e9, 1), 'GB')
        if not dry:
            parts, cur, size = [], [], 0
            for s in series:
                cur.append(s); size += float(s.get('FileSize', 0))
                if size > 8e9:
                    parts.append(cur); cur, size = [], 0
            if cur:
                parts.append(cur)
            done = ours(api, 'datasets/' + key)
            have = {r.get('part'): r for r in rows}
            for n, part in enumerate(parts):
                name = '%s-part%03d.zip' % (key, n)
                sig = hashlib.sha256('\n'.join(s['SeriesInstanceUID'] for s in part).encode()).hexdigest()
                if n in have and have[n].get('signature') == sig and name in done and done[name].size == have[n]['bytes']:
                    say('already there', name); continue
                folder = os.path.join(work, 'nbia'); shutil.rmtree(folder, ignore_errors=True); os.makedirs(folder)

                def one(s):
                    uid = s['SeriesInstanceUID']
                    for i in range(5):
                        p = os.path.join(folder, uid + '.tmp')
                        download(base + 'getImage?SeriesInstanceUID=' + uid, p)
                        try:
                            with zipfile.ZipFile(p) as z:
                                dcm = [x for x in z.namelist() if x.lower().endswith('.dcm')]
                                if len(dcm) == int(s.get('ImageCount', 0)):
                                    for x in z.namelist():
                                        if not x.endswith('/'):
                                            d = os.path.join(folder, uid, os.path.basename(x)); os.makedirs(os.path.dirname(d), exist_ok=True)
                                            with z.open(x) as a, open(d, 'wb') as b:
                                                shutil.copyfileobj(a, b)
                                    os.remove(p); return
                        except zipfile.BadZipFile:
                            pass
                        time.sleep(20 * (i + 1))
                    raise SystemExit('series incomplete ' + uid)
                with cf.ThreadPoolExecutor(6) as ex:
                    list(ex.map(one, part))
                out = os.path.join(work, name); count = zip_up(folder, out); shutil.rmtree(folder)
                rows[:] = [r for r in rows if r.get('part') != n]
                push(api, key, out, name, rows, part=n, signature=sig, files=count, series=len(part))
            meta = json.dumps(series, indent=1).encode()
            api.upload_file(path_or_fileobj=io.BytesIO(meta), path_in_repo='datasets/%s/SERIES.json' % key, repo_id=REPO, repo_type='dataset', commit_message=key + ': series list')
            for url in clinical_links(src):
                p = os.path.join(work, 'c'); download(url, p)
                nm = urllib.parse.unquote(url.split('?')[0].rsplit('/', 1)[1])
                api.upload_file(path_or_fileobj=p, path_in_repo='datasets/%s/%s' % (key, nm), repo_id=REPO, repo_type='dataset', commit_message='%s: %s' % (key, nm))

    elif kind == 'faspex':
        src = ref
        html = page(ref).decode('utf-8', 'replace')
        if e['page_must'] not in ' '.join(re.sub(r'<[^>]+>', ' ', html).split()):
            raise SystemExit('the page no longer states the licence')
        links = re.findall(r'https://faspex\.cancerimagingarchive\.net/aspera/faspex/public/package\?context=[A-Za-z0-9_=%-]+', html)
        if not links:
            raise SystemExit('no public download link on the page')
        say('public package link found;', len(set(links)))
        if not dry:
            folder = os.path.join(work, 'asp'); os.makedirs(folder, exist_ok=True)
            subprocess.run(['ascli', 'faspex5', 'packages', 'receive', '--url=' + links[0], '--to-folder=' + folder], check=True)
            out = os.path.join(work, key + '.zip'); count = zip_up(folder, out)
            if os.path.getsize(out) < 1e9:
                raise SystemExit('the package is smaller than the page says')
            rows[:] = []
            push(api, key, out, key + '.zip', rows, files=count)
            for url in clinical_links(ref):
                p = os.path.join(work, 'c'); download(url, p)
                nm = urllib.parse.unquote(url.split('?')[0].rsplit('/', 1)[1])
                api.upload_file(path_or_fileobj=p, path_in_repo='datasets/%s/%s' % (key, nm), repo_id=REPO, repo_type='dataset', commit_message='%s: %s' % (key, nm))

    elif kind == 'commons':
        src = 'https://commons.wikimedia.org/wiki/User:Mikael_H%C3%A4ggstr%C3%B6m'
        found = commons_normals()
        say(len(found), 'normal radiographs under CC0 by the author')
        for t, v in found.items():
            say('  ', t)
        if len(found) < 5:
            raise SystemExit('too few found; check the search')
        if not dry:
            folder = os.path.join(work, 'haggstrom'); os.makedirs(folder, exist_ok=True)
            index = []
            for t, v in sorted(found.items()):
                nm = t.split(':', 1)[1].replace('/', '_')
                download(v['url'], os.path.join(folder, nm)); time.sleep(12)
                if hashlib.sha1(open(os.path.join(folder, nm), 'rb').read()).hexdigest() != v['sha1']:
                    raise SystemExit('checksum mismatch ' + nm)
                index.append(dict(file=nm, page=v['page'], licence=v['licence'], width=v['width'], height=v['height']))
            open(os.path.join(folder, 'INDEX.json'), 'w').write(json.dumps(index, indent=1))
            out = os.path.join(work, key + '.zip'); count = zip_up(folder, out)
            rows[:] = []
            push(api, key, out, key + '.zip', rows, files=count)

    elif kind == 'nihboxes':
        src = 'https://nihcc.app.box.com/v/ChestXray-NIHCC'
        boxes = hf_hub_download(REPO, ref + '/BBox_List_2017.csv', repo_type='dataset', local_dir=work + '/nih')
        names = {l.split(',')[0] for l in open(boxes).read().splitlines()[1:] if l.strip()}
        say(len(names), 'films carry a box')
        if not dry:
            folder = os.path.join(work, 'boxed'); os.makedirs(folder, exist_ok=True)
            got = set()
            for i in range(1, 13):
                z = hf_hub_download(REPO, '%s/images/images_%03d.zip' % (ref, i), repo_type='dataset', local_dir=work + '/nih')
                with zipfile.ZipFile(z) as a:
                    for info in a.infolist():
                        b = os.path.basename(info.filename)
                        if b in names:
                            with a.open(info) as s, open(os.path.join(folder, b), 'wb') as d:
                                shutil.copyfileobj(s, d)
                            got.add(b)
                os.remove(z)
                say('shard', i, 'found so far', len(got))
            if got != names:
                raise SystemExit('missing %d boxed films' % len(names - got))
            shutil.copy(boxes, os.path.join(folder, 'BBox_List_2017.csv'))
            out = os.path.join(work, key + '.zip'); count = zip_up(folder, out)
            rows[:] = []
            push(api, key, out, key + '.zip', rows, files=count)
    else:
        raise SystemExit('unknown kind ' + kind)

    if dry:
        say('DRY RUN: licence and listing checked'); return
    if not rows:
        raise SystemExit('nothing was uploaded')
    credits(api, key, e, src)
    say('VERIFIED', key, len(rows), 'files,', round(sum(r['bytes'] for r in rows) / 1e9, 2), 'GB')


def clinical_links(url):
    """The spreadsheets that carry the diagnoses, listed beside the pictures on a collection page."""
    html = page(url).decode('utf-8', 'replace')
    return sorted(set(re.findall(r'https://www\.cancerimagingarchive\.net/wp-content/uploads/[^"\'<> ]+\.(?:xlsx|csv|zip)', html)))


def commons_normals():
    def api(params):
        u = 'https://commons.wikimedia.org/w/api.php?' + urllib.parse.urlencode(dict(params, format='json', maxlag=5))
        for i in range(8):
            try:
                return json.load(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=90))
            except Exception as e:
                err = e; time.sleep(30 * (i + 1))
        raise SystemExit('commons: %s' % err)
    out = {}
    for q in ('X-ray of normal Häggström', 'normal radiograph Häggström', 'radiography of normal Häggström', 'normal X-ray Häggström'):
        cont = {}
        while True:
            j = api(dict(action='query', generator='search', gsrsearch=q, gsrnamespace=6, gsrlimit=50, prop='imageinfo', iiprop='url|size|user|sha1|extmetadata', **cont))
            for p in j.get('query', {}).get('pages', {}).values():
                ii = p['imageinfo'][0]; m = ii.get('extmetadata', {})
                lic = m.get('LicenseShortName', {}).get('value', '')
                who = re.sub('<[^>]+>', '', m.get('Artist', {}).get('value', '')) + ' ' + ii['user']
                t = p['title']
                if 'Häggström' in who and re.search(r'(?i)\bnormal\b', t) and re.search(r'(?i)x-?ray|radiogra', t) and re.search(r'\.(jpe?g|png)$', t, re.I) and lic.startswith('CC0'):
                    out[t] = dict(url=ii['url'], page=ii['descriptionurl'], licence=lic, width=ii['width'], height=ii['height'], sha1=ii['sha1'])
            cont = j.get('continue') or {}
            time.sleep(5)
            if not cont or int(cont.get('gsroffset', 0)) > 300:
                break
    return out


def licences():
    api = HfApi()
    doc = json.load(open(hf_hub_download(REPO, 'LICENCE_CLASSES.json', repo_type='dataset', local_dir='/tmp/lic')))
    lines = {f['path']: f for f in doc['folders']}
    for key, e in SETS.items():
        dest = 'datasets/' + key
        if 'CREDITS.txt' in ours(api, dest):
            lines[dest] = dict(path=dest, licence_class=e['cls'], licence=e['lic'], note='%s. Checked by: %s' % (e['what'], e['who']))
    # folders that are gone lose their line
    present = {f.path for f in api.list_repo_tree(REPO, path_in_repo='datasets', repo_type='dataset')}
    for p in list(lines):
        if p.startswith('datasets/') and '/'.join(p.split('/')[:2]) not in present:
            del lines[p]
    doc['folders'] = sorted(lines.values(), key=lambda f: f['path']); doc['updated'] = str(datetime.date.today())
    api.upload_file(path_or_fileobj=io.BytesIO((json.dumps(doc, indent=1) + '\n').encode()), path_in_repo='LICENCE_CLASSES.json', repo_id=REPO, repo_type='dataset', commit_message='licence classes: verified X-ray sources')
    say('licence lines', len(doc['folders']))


if __name__ == '__main__':
    k = os.environ['KEY']
    licences() if k == 'licences' else copy(k)
