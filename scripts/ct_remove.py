"""Delete the CT scans we hold that no medical professional looked at (owner's order, 2026-12-24).
What goes is fixed here, not taken from the run form. PART is vh, phantom or ts. Only lists unless YES=1.

vh       the Visible Human CT pictures of two cadavers (and its few X-rays): no medical review recorded.
phantom  the one brain set with a CT in it (OpenNeuro ds006123): that CT is of a printed plastic phantom.
ts       TotalSegmentator: the 24 cases added in version 2 (s1406 to s1429): no report and no review recorded.
"""
import csv, hashlib, io, json, os, re, shutil, subprocess, sys, tarfile, zipfile
from huggingface_hub import HfApi, CommitOperationAdd, CommitOperationDelete, hf_hub_download

R = 'Middle-child/moby-public-assets'   # gated: every read needs the token (HF_TOKEN, picked up by the library)
api = HfApi()
yes = os.environ.get('YES') == '1'
part = os.environ.get('PART', '')
WORK = os.environ.get('WORK', '/tmp/ctwork')
DATE = '2026-12-24'


def tree(folder):
    return [f for f in api.list_repo_tree(R, path_in_repo=folder, repo_type='dataset', recursive=True) if hasattr(f, 'size')]


def one(path):
    info = api.get_paths_info(R, [path], repo_type='dataset')
    if not info:
        raise SystemExit('not found on the hub: ' + path)
    return info[0]


def local(path):
    return hf_hub_download(R, path, repo_type='dataset', local_dir=os.path.join(WORK, 'hub'))


def read(path):
    with open(local(path), 'rb') as f:
        return f.read()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def fetch(path, dest):
    """Download one hub file and check it against the hub's own checksum."""
    info = one(path)
    os.replace(local(path), dest)
    if os.path.getsize(dest) != info.size:
        raise SystemExit('size differs after download: ' + path)
    want = info.lfs.sha256 if info.lfs else None
    if want and sha_file(dest) != want:
        raise SystemExit('checksum differs after download: ' + path)
    print('fetched and checked', path, info.size, flush=True)


def check_upload(path, local):
    info = one(path)
    if not info.lfs or info.lfs.sha256 != sha_file(local) or info.size != os.path.getsize(local):
        raise SystemExit('the uploaded file does not match ours: ' + path)
    print('uploaded and checked', path, info.size, flush=True)


# ---------------------------------------------------------------- Visible Human
VH = 'datasets/visible-human'
VH_GONE = ['%s-Images/PNG_format/radiological/%s' % p for p in (
    ('Female', 'normalCT'), ('Female', 'normalCTHeaders'),
    ('Male', 'frozenCT'), ('Male', 'frozenCTHeaders'), ('Male', 'normalCT'), ('Male', 'normalCTHeaders'), ('Male', 'scoutCT'),
    ('Male', 'xray14'), ('Male', 'xray8'))]


def gone_vh(path):
    rel = path[len(VH) + 1:] if path.startswith(VH + '/') else path
    return any(rel.startswith(d + '/') for d in VH_GONE)


def visible_human():
    files = tree(VH)
    doomed = [f for f in files if gone_vh(f.path)]
    for d in VH_GONE:
        fs = [f for f in doomed if f.path.startswith(VH + '/' + d + '/')]
        print('%s %s: %d files, %.3f GB' % ('DELETE' if yes else 'would delete', d, len(fs), sum(f.size for f in fs) / 1e9))
    print('total', len(doomed), 'files; kept', len(files) - len(doomed))
    if not doomed:
        print('already gone')
        return
    lst = json.loads(read(VH + '/_filelist.json'))
    kept = [row for row in lst if not gone_vh(row[0])]
    print('file list:', len(lst), '->', len(kept), '(so a re-run of the copy job cannot bring them back)')
    if len(lst) - len(kept) > len(doomed):
        raise SystemExit('the file list would lose more than is deleted; stopping')
    ops = [CommitOperationDelete(path_in_repo=VH + '/' + d + '/', is_folder=True) for d in VH_GONE
           if any(f.path.startswith(VH + '/' + d + '/') for f in doomed)]
    ops.append(CommitOperationAdd(VH + '/_filelist.json', json.dumps(kept).encode()))
    for f in files:
        if f.path.startswith(VH + '/_index/') and f.path.endswith('.json'):
            sh = json.loads(read(f.path))
            sh['files'] = [x for x in sh['files'] if not gone_vh(x['path'])]
            sh['failed'] = [x for x in sh.get('failed', []) if not gone_vh(str(x.get('path', x) if isinstance(x, dict) else x))]
            ops.append(CommitOperationAdd(f.path, json.dumps(sh).encode()))
    credits = read(VH + '/CREDITS.txt').decode()
    credits = credits.replace('the radiological directory (not requested) and ', 'and ')
    credits += ('\nRemoved %s: the CT pictures and the X-ray pictures (radiological/normalCT, frozenCT, scoutCT, xray8, xray14 and '
                'their headers). No medical professional is recorded as having read them, and the owner keeps only scans that one did. '
                'The cryosection photographs and the MRI pictures remain.\n' % DATE)
    ops.append(CommitOperationAdd(VH + '/CREDITS.txt', credits.encode()))
    if yes:
        api.create_commit(R, ops, repo_type='dataset', commit_message='Remove the Visible Human CT and X-ray pictures: no medical review recorded')
        left = [f.path for f in tree(VH) if gone_vh(f.path)]
        if left:
            raise SystemExit('still there: %d files' % len(left))
        print('done; nothing left under the removed folders')


# ---------------------------------------------------------------- the phantom CT
PH = 'datasets/openneuro/openneuro/ds006123.tar'   # the archives ended up one folder deeper than their index says
PH_INDEX = 'datasets/openneuro/index/ds006123.json'
PH_GONE = re.compile(r'(^|/)sub-1/ses-2/ct/[^/]+$|(^|/)template-phantom-ct_[^/]*\.nii\.gz$')


def phantom():
    os.makedirs(WORK, exist_ok=True)
    src, out = os.path.join(WORK, 'in.tar'), os.path.join(WORK, 'out.tar')
    fetch(PH, src)
    gone, kept = [], []
    with tarfile.open(src, 'r:') as a:
        members = a.getmembers()
        doomed = [m for m in members if not m.isdir() and PH_GONE.search(m.name)]
        for m in doomed:
            print('%s %s (%d bytes)' % ('DELETE' if yes else 'would delete', m.name, m.size))
        if not doomed:
            print('already gone')
            return
        if len(doomed) != 3:
            raise SystemExit('expected 3 CT files, found %d; stopping' % len(doomed))
        if not yes:
            return
        names = {m.name for m in doomed}
        with tarfile.open(out, 'w:', format=tarfile.PAX_FORMAT) as b:
            for m in members:
                if m.name in names:
                    gone.append(m.name)
                    continue
                b.addfile(m, a.extractfile(m) if m.isfile() else None)
                kept.append((m.name, m.size, m.type))
    with tarfile.open(out, 'r:') as b:
        now = [(m.name, m.size, m.type) for m in b.getmembers()]
    if now != kept or len(now) != len(members) - 3 or any(PH_GONE.search(n) for n, _, t in now if t != tarfile.DIRTYPE):
        raise SystemExit('the new archive is not what it should be; nothing uploaded')
    api.upload_file(path_or_fileobj=out, path_in_repo=PH, repo_id=R, repo_type='dataset',
                    commit_message='ds006123 without its CT of a printed phantom: no medical review')
    check_upload(PH, out)
    ix = json.loads(read(PH_INDEX))
    ix.update(path=PH, files=ix['files'] - 3, bytes=ix['bytes'] - sum(m.size for m in doomed), md5_checked=ix['md5_checked'] - 3,
              archive_size=os.path.getsize(out), archive_sha256=sha_file(out), date=DATE,
              removed='3 CT files of a printed phantom (%s): no medical review' % DATE)
    api.upload_file(path_or_fileobj=json.dumps(ix).encode(), path_in_repo=PH_INDEX, repo_id=R, repo_type='dataset',
                    commit_message='ds006123 index: without the phantom CT')


# ---------------------------------------------------------------- TotalSegmentator
TS = 'datasets/totalsegmentator-v2.0.1/Totalsegmentator_dataset_v201.zip'
TS_GONE = ['s%04d' % n for n in range(1406, 1430)]


def entries(path):
    with zipfile.ZipFile(path) as z:
        return {i.filename: (i.CRC, i.file_size) for i in z.infolist()}


def total_segmentator():
    os.makedirs(WORK, exist_ok=True)
    zp = os.path.join(WORK, 'ts.zip')
    free = shutil.disk_usage(WORK).free
    size = one(TS).size
    print('free %.1f GB, archive %.1f GB' % (free / 1e9, size / 1e9), flush=True)
    if free < 2 * size + 3e9:
        raise SystemExit('not enough disk to rewrite the archive')
    fetch(TS, zp)
    before = entries(zp)
    doomed = [n for n in before if n.split('/')[0] in TS_GONE]
    with zipfile.ZipFile(zp) as z:
        raw = z.read('meta.csv')
    bom = b'\xef\xbb\xbf' if raw.startswith(b'\xef\xbb\xbf') else b''
    text = raw[len(bom):].decode('utf-8')
    rows = list(csv.DictReader(io.StringIO(text), delimiter=';'))
    bad = [r for r in rows if r['image_id'] in TS_GONE]
    print('%s %d files of %d cases; meta.csv rows %d -> %d' % ('DELETE' if yes else 'would delete', len(doomed), len({n.split('/')[0] for n in doomed}), len(rows), len(rows) - len(bad)))
    if not doomed:
        print('already gone')
        return
    if len(bad) != 24 or len({n.split('/')[0] for n in doomed}) != 24 or any((r.get('pathology') or '').strip() for r in bad):
        raise SystemExit('the 24 cases are not what was checked (they should be exactly those with no pathology entry); stopping')
    if len([r for r in rows if not (r.get('pathology') or '').strip()]) != 24:
        raise SystemExit('other cases have no pathology entry too; stopping to be looked at')
    if not yes:
        return
    lines = text.splitlines(keepends=True)
    kept_lines = [lines[0]] + [l for l in lines[1:] if l.split(';', 1)[0] not in TS_GONE]
    if len(kept_lines) != len(lines) - 24:
        raise SystemExit('meta.csv rows did not filter cleanly')
    meta = os.path.join(WORK, 'meta.csv')
    with open(meta, 'wb') as f:
        f.write(bom + ''.join(kept_lines).encode('utf-8'))
    subprocess.run(['zip', '-q', '-b', WORK, '-d', zp, 'meta.csv'] + [c + '/*' for c in TS_GONE], check=True)
    subprocess.run(['zip', '-q', '-g', '-j', zp, meta], check=True)
    after = entries(zp)
    want = {n: v for n, v in before.items() if n.split('/')[0] not in TS_GONE and n != 'meta.csv'}
    have = {n: v for n, v in after.items() if n != 'meta.csv'}
    if want != have or 'meta.csv' not in after:
        raise SystemExit('the rewritten archive does not hold exactly the remaining files; nothing uploaded')
    subprocess.run(['unzip', '-tqq', zp], check=True)
    print('archive tested: %d files, every remaining one unchanged' % len(after), flush=True)
    api.upload_file(path_or_fileobj=zp, path_in_repo=TS, repo_id=R, repo_type='dataset',
                    commit_message='TotalSegmentator without the 24 cases that have no report or recorded review')
    check_upload(TS, zp)
    credits = read('datasets/totalsegmentator-v2.0.1/CREDITS.txt').decode()
    credits += ('\nChanged %s: cases s1406 to s1429 (added in version 2) and their rows in meta.csv were removed, because no report and '
                'no medical review is recorded for them. The other 1204 cases are unchanged; their organ outlines were checked under '
                'two physicians (Wasserthal et al., Radiology: Artificial Intelligence, 2023).\n' % DATE)
    api.upload_file(path_or_fileobj=credits.encode(), path_in_repo='datasets/totalsegmentator-v2.0.1/CREDITS.txt', repo_id=R,
                    repo_type='dataset', commit_message='TotalSegmentator credits: note the removed cases')


{'vh': visible_human, 'phantom': phantom, 'ts': total_segmentator}.get(part, lambda: sys.exit('PART must be vh, phantom or ts'))()
