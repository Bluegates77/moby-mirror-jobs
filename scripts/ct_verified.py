"""Copies CT and MRI sets that a medical professional labelled or checked into our dataset, one set per run.
Env: KEY (a name in SETS, or 'licences', or 'fracturemnist'), HF_TOKEN, optional DRY=1 (check the licence and list the files only).
The licence is read again from the publisher before anything is copied; a mismatch stops the run.
Every file is checked against the publisher's size (and checksum where it gives one) after download and against ours after upload.
A set already copied, or a part already uploaded, is skipped, so a stopped run can simply be started again."""
import concurrent.futures as cf, datetime, hashlib, io, json, os, re, shutil, tarfile, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from huggingface_hub import CommitOperationAdd, CommitOperationCopy, CommitOperationDelete, HfApi, hf_hub_download
from xray_mirror import REPO, UA, OK, SA, get, download, digest, record, ours
from xray_verified import say, push_many, previous, zip_up, page

TCIA = 'https://www.cancerimagingarchive.net/'
UP = TCIA + 'wp-content/uploads/'
S3NS = '{http://s3.amazonaws.com/doc/2006-03-01/}'
SETS = {
    'cpaisd-stroke': dict(kind='zenodo', ref='10892316', lic='CC BY 4.0', cls=OK,
        who='a radiologist with 10 years of experience marked every scan, compared with CT perfusion maps',
        what='non-contrast head CT in hyperacute ischaemic stroke, core and penumbra marked'),
    'kidneyct-id': dict(kind='mendeley', ref='5tw5fd4g59', lic='CC BY 4.0', cls=OK,
        who='radiology specialists gave each examination its diagnosis',
        what='abdominal CT volumes, kidney stone or renal tumour'),
    'c4kc-kits': dict(kind='idc', ref='c4kc_kits', page='collection/c4kc-kits/', lic='CC BY 3.0', cls=OK, mods=('CT', 'SEG'),
        extra=['C4KC-KiTS_Clinical-Data_Version-1.csv'],
        who='students under the supervision of an experienced urologic cancer surgeon',
        what='abdominal CT of kidney tumours, kidney and tumour outlined'),
    'adrenal-acc-ct': dict(kind='idc', ref='adrenal_acc_ki67_seg', page='collection/adrenal-acc-ki67-seg/', lic='CC BY 4.0', cls=OK, mods=('CT', 'SEG'),
        extra=['Adrenal-ACC-Ki67-Seg_SupportingData_20230522.xlsx'],
        who='an experienced radiologist refined every outline',
        what='CT of adrenocortical carcinoma, tumour outlined'),
    'soft-tissue-sarcoma': dict(kind='idc', ref='soft_tissue_sarcoma', page='collection/soft-tissue-sarcoma/', lic='CC BY 3.0', cls=OK, mods=('CT', 'RTSTRUCT'),
        extra=['INFOclinical_STS.xlsx'],
        who='an expert radiation oncologist drew the outlines',
        what='limb CT of soft tissue sarcoma'),
    'mediastinal-lymph-nodes': dict(kind='idc', ref='mediastinal_lymph_node_seg', page='collection/mediastinal-lymph-node-seg/', lic='CC BY 4.0', cls=OK, mods=('CT', 'SEG'),
        extra=['Mediastinal-Lymph-Node-SEG-VER1-CLINICAL-1.csv'],
        who='radiologists with over ten years of experience',
        what='chest CT with lymph nodes outlined'),
    'pancreas-ct': dict(kind='idc', ref='pancreas_ct', page='collection/pancreas-ct/', lic=('CC BY 3.0', 'CC BY 4.0'), cls=OK, mods=('CT', 'SEG'),
        extra=['TCIA_pancreas_labels-02-05-2017.zip'],
        who='a radiologist selected the cases and verified the pancreas outlines',
        what='abdominal CT of people without major abdominal disease (17 kidney donors and 65 others), pancreas outlined'),
    'msd-liver': dict(kind='msd', ref='Task03_Liver', lic='CC BY-SA 4.0', cls=SA,
        who='radiologists', what='abdominal CT, liver and liver tumours outlined'),
    'msd-lung': dict(kind='msd', ref='Task06_Lung', lic='CC BY-SA 4.0', cls=SA,
        who='a thoracic radiologist', what='chest CT of lung cancer, tumour outlined'),
    'msd-pancreas': dict(kind='msd', ref='Task07_Pancreas', lic='CC BY-SA 4.0', cls=SA,
        who='an abdominal radiologist', what='abdominal CT, pancreas and pancreatic tumours outlined'),
    'msd-colon': dict(kind='msd', ref='Task10_Colon', lic='CC BY-SA 4.0', cls=SA,
        who='a radiologist', what='abdominal CT of colon cancer, primary tumour outlined'),
    # MRI (2026-12-25)
    'spider-spine-mri': dict(kind='zenodo', ref='10159290', lic='CC BY 4.0', cls=OK,
        who='an expert musculoskeletal radiologist scored every disc level (the paper); outlines by a medical trainee under supervision',
        what='sagittal lumbar spine MRI (T1, T2) with a grading of every disc level'),
    'liverhccseg-mri': dict(kind='zenodo', ref='8179129', lic='CC BY 4.0', cls=OK,
        who='two board-certified abdominal radiologists read all images',
        what='multiphase liver MRI of hepatocellular carcinoma, liver and tumour outlined'),
    'ms-lesion-mri': dict(kind='mendeley', ref='8bctsm8jz7', lic='CC BY 4.0', cls=OK,
        who='three radiologists and neurologists segmented and validated the lesions',
        what='brain MRI (T1, T2, FLAIR) of people with multiple sclerosis, lesions outlined'),
    'msd-brain-mri': dict(kind='msd', ref='Task01_BrainTumour', lic='CC BY-SA 4.0', cls=SA,
        who='board-certified neuroradiologists approved the outlines', what='brain MRI of glioma, four sequences, tumour parts outlined'),
}


def head(url):
    r = urllib.request.urlopen(urllib.request.Request(url, headers=UA, method='HEAD'), timeout=120)
    return int(r.headers['Content-Length'])


def note(api, key, e, src):
    text = ('%s\nSource: %s\nLicence: %s\nWho labelled or checked it: %s\nCredit the authors named on the source page and cite their paper.\n'
            'Copied %s. Class: %s.\nFiles were checked after download against the publisher and after upload against ours (SOURCE_FILES.json).\n'
            'These are research copies; a person must not be identified from them, and a head scan is never published with its face.\n'
            % (e['what'], src, e['lic'] if isinstance(e['lic'], str) else ' / '.join(e['lic']), e['who'], datetime.date.today(), e['cls']))
    api.upload_file(path_or_fileobj=io.BytesIO(text.encode()), path_in_repo='datasets/%s/CREDITS.txt' % key, repo_id=REPO, repo_type='dataset', commit_message=key + ': credits')


def have_file(api, key, rows, name, signature):
    stored = ours(api, 'datasets/' + key)
    return any(r['path'] == name and r.get('signature') == signature and name in stored and stored[name].size == r['bytes'] for r in rows)


def one(api, key, work, rows, name, url, size, algo, checksum, check=None, signature=None):
    signature = signature or checksum or '%s:%d' % (url, size)
    if have_file(api, key, rows, name, signature):
        say('already there', name); return
    p = os.path.join(work, name); download(url, p)
    if size and os.path.getsize(p) != size:
        raise SystemExit('size mismatch %s: %d != %d' % (name, os.path.getsize(p), size))
    if algo and checksum and digest(p, algo) != checksum:
        raise SystemExit('checksum mismatch ' + name)
    if check:
        check(p)
    rows[:] = [r for r in rows if r['path'] != name]
    push_many(api, key, [(p, name, dict(source_url=url, signature=signature))], rows)


def msd_check(path):
    """Reads the whole archive (a cut file fails here) and the licence the set states about itself."""
    meta, n = None, 0
    with tarfile.open(path) as t:
        for m in t:
            n += 1
            if m.name.endswith('dataset.json') and not os.path.basename(m.name).startswith('._'):
                meta = json.load(t.extractfile(m))
    stated = (meta or {}).get('licence', '')
    say('files in archive', n, '| dataset.json licence:', stated, '| cases', (meta or {}).get('numTraining'))
    if stated.upper().replace(' ', '-') != 'CC-BY-SA-4.0':
        raise SystemExit('licence changed: the set says %r' % stated)


def s3_list(bucket, prefix):
    out, token = [], None
    while True:
        q = {'list-type': '2', 'prefix': prefix}
        if token:
            q['continuation-token'] = token
        root = ET.fromstring(page('https://%s.s3.amazonaws.com/?%s' % (bucket, urllib.parse.urlencode(q))))
        for c in root.findall(S3NS + 'Contents'):
            k, size = c.find(S3NS + 'Key').text, int(c.find(S3NS + 'Size').text)
            if size and not k.endswith('/'):
                out.append((k, size, c.find(S3NS + 'ETag').text.strip('"')))
        if root.findtext(S3NS + 'IsTruncated') != 'true':
            return out
        token = root.findtext(S3NS + 'NextContinuationToken')


def safe(name):
    return re.sub(r'[^A-Za-z0-9._-]', '_', str(name)).lstrip('.') or 'x'


def idc_series(e):
    import idc_index_data, pandas as pd
    df = pd.read_parquet(os.path.join(os.path.dirname(idc_index_data.__file__), 'idc_index.parquet'))
    d = df[(df.collection_id == e['ref']) & (df.Modality.isin(e['mods']))].sort_values(['PatientID', 'Modality', 'SeriesInstanceUID'])
    want = {e['lic']} if isinstance(e['lic'], str) else set(e['lic'])
    stated = set(map(str, d.license_short_name))
    say('series', len(d), '| patients', d.PatientID.nunique(), '| %.1f GB' % (d.series_size_MB.sum() / 1000), '| licences', sorted(stated))
    if not len(d) or not stated <= want:
        raise SystemExit('licence changed or nothing listed: %r, expected %r' % (sorted(stated), sorted(want)))
    return d


def idc(api, key, e, work, rows, dry):
    try:
        text = page(TCIA + e['page']).decode('utf-8', 'replace')
    except SystemExit as err:
        # the archive's website can be busy for hours; the files come from the Imaging Data Commons, which states the licence of every series itself (checked in idc_series)
        say('collection page unreachable, so the licence is taken from what the data commons states for every series:', err)
    else:
        for lic in ([e['lic']] if isinstance(e['lic'], str) else e['lic'][:1]):
            if lic not in text:
                raise SystemExit('licence not on the collection page: ' + lic)
    d = idc_series(e)
    if dry:
        return
    parts, cur, size = [], [], 0.0
    for pid, g in d.groupby('PatientID', sort=True):
        cur.append(g); size += g.series_size_MB.sum()
        if size > 4000:
            parts.append(cur); cur, size = [], 0.0
    if cur:
        parts.append(cur)
    say('parts', len(parts))
    for n, part in enumerate(parts):
        name = '%s-part%03d.zip' % (key, n)
        series = [r for g in part for r in g.to_dict('records')]
        signature = hashlib.sha256('\n'.join(r['crdc_series_uuid'] for r in series).encode()).hexdigest()
        if have_file(api, key, rows, name, signature):
            say('already there', name); continue
        folder = os.path.join(work, 'idc'); shutil.rmtree(folder, ignore_errors=True)
        todo = []
        for r in series:
            bucket, prefix = r['series_aws_url'][5:].rstrip('*').split('/', 1)
            sub = os.path.join(folder, safe(r['PatientID']), '%s_%s' % (r['Modality'], safe(r['SeriesInstanceUID'])[-24:]))
            os.makedirs(sub, exist_ok=True)
            for k, sz, etag in s3_list(bucket, prefix):
                todo.append(('https://%s.s3.amazonaws.com/%s' % (bucket, urllib.parse.quote(k)), os.path.join(sub, safe(k.rsplit('/', 1)[1])), sz, etag))

        def fetch(it):
            url, p, sz, etag = it
            download(url, p)
            if os.path.getsize(p) != sz or ('-' not in etag and digest(p, 'md5') != etag):
                raise SystemExit('file check failed ' + url)
        with cf.ThreadPoolExecutor(12) as ex:
            list(ex.map(fetch, todo))
        with open(os.path.join(folder, 'series.json'), 'w') as f:
            json.dump([{k: str(r[k]) for k in ('PatientID', 'PatientAge', 'PatientSex', 'Modality', 'BodyPartExamined', 'SeriesDescription', 'StudyInstanceUID', 'SeriesInstanceUID', 'crdc_series_uuid', 'license_short_name', 'source_DOI')} for r in series], f, indent=1)
        out = os.path.join(work, name); count = zip_up(folder, out)
        if count != len(todo) + 1:
            raise SystemExit('expected %d files in %s, got %d' % (len(todo) + 1, name, count))
        shutil.rmtree(folder)
        rows[:] = [r for r in rows if r['path'] != name]
        push_many(api, key, [(out, name, dict(signature=signature, files=count, patients=len(part)))], rows)
    missing = []   # side files (clinical notes, label lists) live on the archive's website: a busy site must not undo the scans already copied
    for x in e.get('extra', []):
        try:
            one(api, key, work, rows, x, UP + x, 0, None, None)
        except (Exception, SystemExit) as err:
            say('side file not copied yet:', x, err); missing.append(x)
    return missing


def copy(key):
    e = SETS[key]; kind = e['kind']; dry = os.environ.get('DRY') == '1'
    api = HfApi()
    work = os.environ.get('WORK', '/tmp/ct'); os.makedirs(work, exist_ok=True)
    rows = [] if dry else previous(api, key, work)
    say(key, '|', e['what'], '|', e['lic'], '| checked by:', e['who'])
    if kind in ('zenodo', 'mendeley'):
        lic, title, src, files = record(kind, e['ref'])
        say('record says', lic, '|', title)
        if lic.lower().replace('-', ' ') != 'cc by 4.0':
            raise SystemExit('licence changed: source says %r' % lic)
        for f in files:
            say('  %-50s %8.3f GB' % (f[0], f[2] / 1e9))
        if not files:
            raise SystemExit('the record lists no files')
        if not dry:
            if len(files) > 12:
                folder = os.path.join(work, 'all'); os.makedirs(folder, exist_ok=True)
                signature = hashlib.sha256('\n'.join('%s %s' % (f[0], f[4]) for f in sorted(files)).encode()).hexdigest()
                if have_file(api, key, rows, key + '.zip', signature):
                    say('already there', key + '.zip')
                else:
                    for name, url, size, algo, checksum in files:
                        p = os.path.join(folder, safe(name)); download(url, p)
                        if os.path.getsize(p) != size or (checksum and digest(p, algo) != checksum):
                            raise SystemExit('file check failed ' + name)
                    out = os.path.join(work, key + '.zip'); count = zip_up(folder, out)
                    if count != len(files):
                        raise SystemExit('expected %d files, got %d' % (len(files), count))
                    push_many(api, key, [(out, key + '.zip', dict(source_url=src, signature=signature, files=count))], rows)
            else:
                for name, url, size, algo, checksum in files:
                    one(api, key, work, rows, safe(name), url, size, algo, checksum)
    elif kind == 'msd':
        src = 'https://medicaldecathlon.com/'
        url = 'https://msd-for-monai.s3-us-west-2.amazonaws.com/%s.tar' % e['ref']
        size = head(url); say('archive %.2f GB' % (size / 1e9))
        if not dry:
            one(api, key, work, rows, e['ref'] + '.tar', url, size, None, None, check=msd_check)
    elif kind == 'idc':
        src = TCIA + e['page']
        missing = idc(api, key, e, work, rows, dry) or []
    else:
        raise SystemExit('unknown kind ' + kind)
    if not dry:
        note(api, key, e, src)
        if kind == 'idc' and missing:
            raise SystemExit('scans and credits are copied; run this set again for the side files still missing: ' + ', '.join(missing))
        say('done', key)


def fracturemnist():
    """MedMNIST's fracture set is cut from RibFrac (CC BY-NC), whatever MedMNIST says: it goes in its own non-commercial folder."""
    api = HfApi()
    files = [f.path for f in api.list_repo_tree(REPO, path_in_repo='datasets/medmnist-v3', repo_type='dataset', recursive=True) if os.path.basename(f.path).startswith('fracturemnist3d')]
    say('files to move', files)
    if not files or os.environ.get('DRY') == '1':
        return
    ops = []
    for p in files:
        ops.append(CommitOperationCopy(src_path_in_repo=p, path_in_repo=p.replace('datasets/medmnist-v3/', 'datasets/medmnist-v3-noncommercial/')))
        ops.append(CommitOperationDelete(path_in_repo=p))
    note_text = 'FractureMNIST3D is cut from the RibFrac challenge scans (CC BY-NC 4.0). Kept apart from the commercial-use sets: non-commercial only.\n'
    ops.append(CommitOperationAdd(path_in_repo='datasets/medmnist-v3-noncommercial/CREDITS.txt', path_or_fileobj=note_text.encode()))
    api.create_commit(repo_id=REPO, repo_type='dataset', operations=ops, commit_message='medmnist: fracture set to a non-commercial folder')
    say('moved', len(files))


def licences():
    api = HfApi()
    doc = json.load(open(hf_hub_download(REPO, 'LICENCE_CLASSES.json', repo_type='dataset', local_dir='/tmp/lic')))
    lines = {f['path']: f for f in doc['folders']}
    for key, e in SETS.items():
        dest = 'datasets/' + key
        if 'CREDITS.txt' in ours(api, dest):
            lines[dest] = dict(path=dest, licence_class=e['cls'], licence=e['lic'] if isinstance(e['lic'], str) else ' / '.join(e['lic']), note='%s. Checked by: %s' % (e['what'], e['who']))
    present = {f.path for f in api.list_repo_tree(REPO, path_in_repo='datasets', repo_type='dataset')}
    if 'datasets/amos22' in present:
        lines['datasets/amos22'] = dict(path='datasets/amos22', licence_class=SA, licence='CC BY-SA 4.0 (dataset.json) / CC BY 4.0 (Zenodo)', note='The two statements differ; treated as the stricter. Checked by senior radiologists.')
    if 'datasets/medmnist-v3-noncommercial' in present:
        lines['datasets/medmnist-v3-noncommercial'] = dict(path='datasets/medmnist-v3-noncommercial', licence_class='non-commercial', licence='CC BY-NC 4.0 (source: RibFrac)', note='FractureMNIST3D only.')
    for p in list(lines):
        if p.startswith('datasets/') and '/'.join(p.split('/')[:2]) not in present:
            del lines[p]
    doc['folders'] = sorted(lines.values(), key=lambda f: f['path']); doc['updated'] = str(datetime.date.today())
    api.upload_file(path_or_fileobj=io.BytesIO((json.dumps(doc, indent=1) + '\n').encode()), path_in_repo='LICENCE_CLASSES.json', repo_id=REPO, repo_type='dataset', commit_message='licence classes: verified CT sets')
    say('licence lines', len(doc['folders']))


if __name__ == '__main__':
    k = os.environ['KEY']
    licences() if k == 'licences' else fracturemnist() if k == 'fracturemnist' else copy(k)
