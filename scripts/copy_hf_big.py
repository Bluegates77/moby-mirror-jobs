"""Copies a big public Hugging Face dataset into our repo in verified batches, one shard of SHARDS at a time (file i belongs to shard i % SHARDS).
Per batch (BATCH_GB of files): download, check each LFS file's SHA-256 against the source's own hash, upload in one commit, delete. At the end the shard checks our listing: every file must be there with the same size and SHA-256. Exits non-zero on any difference. Resumable: files already in our copy with the right size and hash are skipped.
Commit-rate cap (128 commits an hour per repo): a shard commits at most every SHARDS*3600/TARGET_PER_HOUR seconds.
Env: SRC, DEST, SHARD, SHARDS, HF_TOKEN, BATCH_GB (default 8), TARGET_PER_HOUR (default 60), MAXFILES (test), DRY=1."""
import os, sys, time, shutil, hashlib, datetime
from huggingface_hub import HfApi, snapshot_download
SRC = os.environ['SRC']; DEST = os.environ['DEST']; SHARD = int(os.environ['SHARD']); SHARDS = int(os.environ['SHARDS'])
BATCH = float(os.environ.get('BATCH_GB', '8')) * 1e9; GAP = SHARDS * 3600.0 / float(os.environ.get('TARGET_PER_HOUR', '60')); MAXF = int(os.environ.get('MAXFILES', '0')); DRY = os.environ.get('DRY') == '1'
R = 'Middle-child/moby-public-assets'; a = HfApi(); work = os.environ.get('RUNNER_TEMP', '/tmp') + '/big%d' % SHARD
src = sorted([f for f in a.list_repo_tree(SRC, repo_type='dataset', recursive=True) if hasattr(f, 'size') and f.path != '.gitattributes'], key=lambda f: f.path)
mine = [f for i, f in enumerate(src) if i % SHARDS == SHARD]
if MAXF: mine = mine[:MAXF]
print('shard', SHARD, '/', SHARDS, 'files', len(mine), 'GB', round(sum(f.size for f in mine) / 1e9, 1), flush=True)
def have():
    try: return {f.path[len(DEST) + 1:]: f for f in a.list_repo_tree(R, path_in_repo=DEST, repo_type='dataset', recursive=True) if hasattr(f, 'size')}
    except Exception: return {}
def same(f, g): return g is not None and g.size == f.size and (not getattr(f, 'lfs', None) or (getattr(g, 'lfs', None) and g.lfs.sha256 == f.lfs.sha256))
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as x:
        for c in iter(lambda: x.read(1 << 24), b''): h.update(c)
    return h.hexdigest()
done = have(); todo = [f for f in mine if not same(f, done.get(f.path))]; print('already copied', len(mine) - len(todo), 'to do', len(todo), flush=True)
batches = []; cur = []; sz = 0
for f in todo:
    cur.append(f); sz += f.size
    if sz >= BATCH: batches.append(cur); cur = []; sz = 0
if cur: batches.append(cur)
last = time.time() - GAP + GAP * SHARD / SHARDS; n = 0
for b in batches:
    shutil.rmtree(work, ignore_errors=True); os.makedirs(work)
    for t in range(4):
        try: snapshot_download(SRC, repo_type='dataset', local_dir=work, allow_patterns=[f.path for f in b], max_workers=8); break
        except Exception as e: print('download retry', str(e)[:100], flush=True); time.sleep(30 * (t + 1))
    for f in b:
        p = os.path.join(work, f.path)
        if not os.path.exists(p) or os.path.getsize(p) != f.size or (getattr(f, 'lfs', None) and sha(p) != f.lfs.sha256): sys.exit('DOWNLOAD CHECK FAILED ' + f.path)
    wait = GAP - (time.time() - last)
    if wait > 0 and not DRY: time.sleep(wait)
    if DRY: print('DRY: would upload', len(b), 'files'); continue
    for t in range(8):
        try: a.upload_folder(repo_id=R, repo_type='dataset', folder_path=work, path_in_repo=DEST, ignore_patterns=['.cache/**'], commit_message='Copy of %s batch (shard %d)' % (SRC, SHARD)); break
        except Exception as e:
            print('upload retry', str(e)[:100], flush=True); time.sleep(60)
            if t == 7: sys.exit('UPLOAD FAILED')
    last = time.time(); n += 1; print('batch', n, 'of', len(batches), 'uploaded,', len(b), 'files', flush=True)
shutil.rmtree(work, ignore_errors=True)
if not DRY:
    done = have(); bad = [f.path for f in mine if not same(f, done.get(f.path))]
    if bad: sys.exit('FINAL CHECK FAILED: %d files differ, first %s' % (len(bad), bad[:3]))
    print('SHARD VERIFIED', len(mine), 'files', flush=True)
