"""Our fallback copy of the browser speech models (Cohere Transcribe 2.0, 4-bit ONNX, Apache-2.0): each file is
fetched from the publisher's pinned revision, checked against its size and SHA-256, and uploaded under
moby-models/speech-gpu/ of the OPEN dataset (the big one is gated: visitors get 401). One commit per model;
then the licence lines, and the copy first made in the gated dataset is removed."""
import datetime, hashlib, io, json, os, shutil, urllib.request
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

REPO = 'Middle-child/moby-site-files'      # open: what visitors can read
BIG = 'Middle-child/moby-public-assets'     # gated: holds LICENCE_CLASSES.json
SPECS = {
 "rjwittams/cohere-transcribe-2-nano-onnx-q4": {
  "rev": "9cc0018099d977756fb517f2f03c118a7661b661",
  "files": {
   "encoder-fp16.onnx": [
    728663,
    "6cedf12c12bf5105f14f8ce2c8147cb3b3ea50bd3279c280c15daea279fe8a70"
   ],
   "encoder-fp16.onnx.data": [
    213176832,
    "cf98a431871280f6ebd481d92f6f43577186950a5318e548567c0dea9f36152b"
   ],
   "encoder.onnx": [
    863923,
    "54c4b2730e5ab9d4aa07fe8fe5f2c12d6119be672cfe2fab8a3dab5e4caff162"
   ],
   "encoder.onnx.data": [
    237529088,
    "e16816f27c11cfb0eb1f18ea5b74cf679a46cbea73710607368637e0b7ef63ff"
   ],
   "decoder.bin": [
    57731072,
    "909d47e667bac64b44c83d1887e96268ba014047ecc380a61a2c54d7bfd9af8e"
   ],
   "decoder.json": [
    10956,
    "623bc25cd666b8bd020b1b03bbbe975e0f33a4114e2949b163dbd31993d9bc1c"
   ]
  }
 },
 "rjwittams/cohere-transcribe-2-onnx-q4": {
  "rev": "b9c7d3f8e0432961622014271c96cad6b58dce82",
  "files": {
   "encoder-fp16.onnx": [
    1592185,
    "31df512d70eb39bea18bed93c7a89ea801c15a19e80e3cd533abb0ba67c19273"
   ],
   "encoder-fp16.onnx.data": [
    1154341376,
    "5ce8b417f97ebd42b3561730f018d0439e49085958cb28273245898ac4bdb6ac"
   ],
   "encoder.onnx": [
    1880180,
    "236fc46345119c166ee66db253ae88001f5919b1f3bf49b745bc6d3e4ad4658f"
   ],
   "encoder.onnx.data": [
    1282897920,
    "a9b43e1515e0fa5e842f759ce490e03fe60d8c32354b9fb704cb406e60ea2290"
   ],
   "decoder.bin": [
    94486528,
    "6ce634db92d23012f2939c3f0562dc20f9d53a7ccd0ae20e9b52fe3c379b74b3"
   ],
   "decoder.json": [
    20996,
    "0ff9af4aeb859792cc7b9ffe54492cd5dc101da222f426505c526893928205e1"
   ]
  }
 }
}

api = HfApi()
APACHE = urllib.request.urlopen('https://www.apache.org/licenses/LICENSE-2.0.txt', timeout=60).read()
assert b'Apache License' in APACHE
for repo, s in SPECS.items():
    dest = 'moby-models/speech-gpu/' + repo.replace('/', '__')
    work = '/tmp/' + repo.split('/')[1]
    ops = []
    for name, (size, sha) in s['files'].items():
        path = hf_hub_download(repo, name, revision=s['rev'], local_dir=work)
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 22), b''):
                h.update(chunk)
        assert os.path.getsize(path) == size and h.hexdigest() == sha, 'differs from the pin: ' + repo + ' ' + name
        ops.append(CommitOperationAdd(dest + '/' + name, path))
    credit = ('Cohere Transcribe 2.0 (Cohere Labs), 4-bit ONNX conversion from https://huggingface.co/%s at revision %s.\n'
              'Licence: Apache-2.0 (the model card). Copied unchanged.\n') % (repo, s['rev'])
    ops.append(CommitOperationAdd(dest + '/CREDITS.txt', io.BytesIO(credit.encode())))
    ops.append(CommitOperationAdd(dest + '/LICENSE', io.BytesIO(APACHE)))
    api.create_commit(REPO, ops, repo_type='dataset', commit_message='speech models: copy of ' + repo)
    have = {e.path: e.size for e in api.list_repo_tree(REPO, path_in_repo=dest, repo_type='dataset')}
    for name, (size, sha) in s['files'].items():
        assert have.get(dest + '/' + name) == size, 'not there in full: ' + name
    print('copied and listed', dest, len(s['files']))
    shutil.rmtree(work)

doc = json.load(open(hf_hub_download(BIG, 'LICENCE_CLASSES.json', repo_type='dataset', local_dir='/tmp/lic')))
lines = {f['path']: f for f in doc['folders']}
for repo, s in SPECS.items():
    short = 'moby-models/speech-gpu/' + repo.replace('/', '__')
    lines.pop(short, None)
    p = 'moby-site-files/' + short
    lines[p] = dict(path=p, licence_class='commercial-ok-with-conditions', licence='Apache-2.0', note='Cohere Transcribe 2.0, 4-bit ONNX conversion (%s); keep the licence and credit' % repo)
doc['folders'] = sorted(lines.values(), key=lambda f: f['path'])
doc['updated'] = str(datetime.date.today())
api.upload_file(path_or_fileobj=io.BytesIO((json.dumps(doc, indent=1) + '\n').encode()), path_in_repo='LICENCE_CLASSES.json', repo_id=BIG, repo_type='dataset', commit_message='licence classes: speech models')
print('licence lines', len(doc['folders']))

old = [e.path for e in api.list_repo_tree(BIG, path_in_repo='moby-models', repo_type='dataset') if e.path == 'moby-models/speech-gpu']
if old:
    api.delete_folder('moby-models/speech-gpu', repo_id=BIG, repo_type='dataset', commit_message='speech models: moved to the open dataset')
    print('removed the gated duplicate')
