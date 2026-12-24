"""Puts the X-ray films the site's viewer shows (folder pack/ of the branch this runs on) into our public
Hugging Face dataset in one commit, then reads every film back through the address the page uses and checks it."""
import hashlib, io, json, datetime, os, sys, time, urllib.request
from huggingface_hub import HfApi, hf_hub_download, CommitOperationAdd, CommitOperationDelete

REPO = 'Middle-child/moby-public-assets'
DEST = 'site-assets/scans/xray'
BASE = 'https://huggingface.co/datasets/%s/resolve/main/%s/' % (REPO, DEST)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(url):
    for attempt in range(5):
        try:
            h = {'Authorization': 'Bearer ' + os.environ['HF_TOKEN']} if os.environ.get('HF_TOKEN') else {}
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=90) as r:
                return r.read(), r.headers
        except Exception as e:  # rate limit or a slow edge: wait and ask again
            print('retry', url, e, flush=True)
            time.sleep(10 * (attempt + 1))
    read.failed = getattr(read, 'failed', 0) + 1
    if read.failed > 3:
        sys.exit('reading back is not working, stopping instead of retrying every film')
    return b'', {}


def main():
    api = HfApi()
    films = json.load(open('pack/catalog.json'))['films']
    for f in films:  # every film named is here, is that exact file, and is a JPEG
        b = open('pack/%s.jpg' % f['id'], 'rb').read()
        assert sha(b) == f['sha'] and b[:3] == b'\xff\xd8\xff', f['id']
    names = {f['id'] + '.jpg' for f in films} | {'catalog.json', 'CREDITS.txt'}
    assert set(os.listdir('pack')) == names, sorted(set(os.listdir('pack')) ^ names)

    ops = [CommitOperationAdd(path_in_repo=DEST + '/' + n, path_or_fileobj='pack/' + n) for n in sorted(names)]
    try:
        old = [e.path for e in api.list_repo_tree(REPO, path_in_repo=DEST, repo_type='dataset')]
    except Exception:
        old = []
    ops += [CommitOperationDelete(path_in_repo=p) for p in old if p.split('/')[-1] not in names]

    doc = json.load(open(hf_hub_download(REPO, 'LICENCE_CLASSES.json', repo_type='dataset', local_dir='/tmp/lic')))
    lines = {x['path']: x for x in doc['folders']}
    lines[DEST] = dict(path=DEST, licence_class='commercial-ok-with-conditions',
                       licence='per source, listed in CREDITS.txt beside the films (CC BY 4.0, CC BY 2.0 UK, CC0, NIH and RSNA terms): credit required',
                       note='%d X-ray films the viewer shows, each labelled or checked by a medical professional' % len(films))
    doc['folders'] = sorted(lines.values(), key=lambda x: x['path'])
    doc['updated'] = str(datetime.date.today())
    ops.append(CommitOperationAdd(path_in_repo='LICENCE_CLASSES.json', path_or_fileobj=io.BytesIO((json.dumps(doc, indent=1) + '\n').encode())))

    for attempt in range(6):
        try:
            api.create_commit(REPO, ops, commit_message='viewer films: %d checked X-rays' % len(films), repo_type='dataset')
            break
        except Exception as e:  # the hub allows a limited number of commits an hour
            print('commit failed', e)
            if attempt == 5:
                raise
            time.sleep(600)

    wrong = []
    for f in films:
        b, head = read(BASE + f['id'] + '.jpg')
        if sha(b) != f['sha']:
            wrong.append(f['id'])
    print('read back', len(films), 'films; wrong:', wrong)
    if wrong:
        sys.exit(1)


main()
