"""Splits our S2ORC copy by licence into separate folders (the original copy is NOT touched or deleted). One shard of SHARDS of the parquet files.
Per paper: licence = S2ORC's own field if set, else the licence OpenAlex records for its DOI (reports/s2orc_licence/oa_shard*.jsonl.gz). Papers that have a PubMed Central or arXiv id are skipped (already held). Output rows keep every column and add `licence` and `licence_source`.
  datasets/s2orc-cc/commercial/<file>      CC BY, CC BY-SA, CC BY-ND, CC0, public domain
  datasets/s2orc-cc/noncommercial/<file>   CC BY-NC, -NC-SA, -NC-ND
  datasets/s2orc-cc/unresolved/<file>      no licence in S2ORC or OpenAlex (to be checked against Crossref)
  datasets/s2orc-cc/done/<file>.json       per-file counts (also the resume marker)
Other wordings (publisher-specific, implied-oa, ...) are counted but not copied. Commit-rate cap: one commit per shard every SHARDS*3600/TARGET_PER_HOUR seconds.
Env: SHARD, SHARDS, HF_TOKEN, TARGET_PER_HOUR (100), STAGE_GB (5), LIMIT (test), DRY=1."""
import os, json, gzip, time, random, shutil, collections
import pyarrow.parquet as pq, pyarrow as pa
from huggingface_hub import HfApi, hf_hub_download
R = 'Middle-child/moby-public-assets'; SRC = 'datasets/s2orc-full-third-party'; DEST = 'datasets/s2orc-cc'
SHARD = int(os.environ['SHARD']); SHARDS = int(os.environ['SHARDS']); GAP = SHARDS * 3600.0 / float(os.environ.get('TARGET_PER_HOUR', '100')); STAGE = float(os.environ.get('STAGE_GB', '5')) * 1e9
LIMIT = int(os.environ.get('LIMIT', '0')); DRY = os.environ.get('DRY') == '1'; W = os.environ.get('RUNNER_TEMP', '/tmp') + '/split%d' % SHARD
a = HfApi()
COMM = {'ccby', 'cc-by', 'cc0', 'ccbysa', 'cc-by-sa', 'ccbynd', 'cc-by-nd', 'pd', 'public-domain'}
def klass(l):
    l = (l or '').lower().strip()
    if not l: return 'none'
    if l in COMM: return 'commercial'
    if l.startswith('ccbync') or l.startswith('cc-by-nc'): return 'noncommercial'
    return 'other'
def retry(fn, *args, **kw):
    for t in range(12):
        try: return fn(*args, **kw)
        except Exception as e: time.sleep(min(300, 10 * 2 ** t) + random.random() * 10); err = e
    raise SystemExit('gave up: %s' % err)
oa = {}
for i in range(20):
    p = retry(hf_hub_download, R, 'reports/s2orc_licence/oa_shard%02d.jsonl.gz' % i, repo_type='dataset')
    for l in gzip.open(p, 'rt'):
        r = json.loads(l)
        if r.get('licence'): oa[r['doi']] = r['licence']
print('OpenAlex licences known for', len(oa), 'DOIs', flush=True)
files = sorted(f.path for f in a.list_repo_tree(R, path_in_repo=SRC, repo_type='dataset') if f.path.endswith('.parquet'))
mine = [p for i, p in enumerate(files) if i % SHARDS == SHARD]
if LIMIT: mine = mine[:LIMIT]
try: done = {f.path.split('/')[-1][:-5] for f in a.list_repo_tree(R, path_in_repo=DEST + '/done', repo_type='dataset')}
except Exception: done = set()
todo = [p for p in mine if os.path.basename(p)[:-8] not in done]; print('shard', SHARD, 'files', len(mine), 'to do', len(todo), flush=True)
def j(x):
    if isinstance(x, str):
        try: return json.loads(x)
        except Exception: return {}
    return x or {}
shutil.rmtree(W, ignore_errors=True); os.makedirs(W + '/stage'); last = time.time() - GAP + GAP * SHARD / SHARDS; size = 0; pend = []
def size_of(d): return sum(os.path.getsize(os.path.join(q, f)) for q, _, fs in os.walk(d) for f in fs)
def flush():
    global last, size, pend
    if not pend: return
    w = GAP - (time.time() - last)
    if w > 0 and not DRY: time.sleep(w)
    if not DRY: retry(a.upload_folder, repo_id=R, repo_type='dataset', folder_path=W + '/stage', path_in_repo=DEST, commit_message='S2ORC split by licence (shard %d, %d files)' % (SHARD, len(pend)))
    shutil.rmtree(W + '/stage'); os.makedirs(W + '/stage'); last = time.time(); size = 0; pend = []; print('uploaded batch', flush=True)
for p in todo:
    lp = retry(hf_hub_download, R, p, repo_type='dataset', local_dir=W + '/dl'); t = pq.read_table(lp); os.remove(lp)
    ex = t.column('external_ids').to_pylist(); sr = t.column('source').to_pylist(); cl = []; lic = []; src = []; cnt = collections.Counter()
    for e, s in zip(ex, sr):
        e = j(e); s = j(s); o = j(s.get('open_access')) if isinstance(s, dict) else {}
        own = (o.get('license') or '') if isinstance(o, dict) else ''
        if e.get('pubmedcentral') or e.get('arxiv'): c, l, so = 'held', own, 'held'
        elif own: c, l, so = klass(own), own.lower(), 's2orc'
        elif e.get('doi') and str(e['doi']).lower().strip() in oa: l = oa[str(e['doi']).lower().strip()]; c, so = klass(l), 'openalex'
        else: c, l, so = 'none', '', ''
        cl.append(c); lic.append(l); src.append(so); cnt[c] += 1
    name = os.path.basename(p)
    for c, folder in (('commercial', 'commercial'), ('noncommercial', 'noncommercial'), ('none', 'unresolved')):
        idx = [i for i, x in enumerate(cl) if x == c]
        if not idx: continue
        t2 = t.take(pa.array(idx)).append_column('licence', pa.array([lic[i] for i in idx])).append_column('licence_source', pa.array([src[i] for i in idx]))
        os.makedirs('%s/stage/%s' % (W, folder), exist_ok=True); pq.write_table(t2, '%s/stage/%s/%s' % (W, folder, name), compression='zstd')
    os.makedirs(W + '/stage/done', exist_ok=True); json.dump(dict(file=name, rows=t.num_rows, **cnt), open('%s/stage/done/%s.json' % (W, name[:-8]), 'w'))
    pend.append(name); size = size_of(W + '/stage'); print(name, dict(cnt), flush=True)
    if size >= STAGE: flush()
flush(); print('SHARD DONE', SHARD, flush=True)
