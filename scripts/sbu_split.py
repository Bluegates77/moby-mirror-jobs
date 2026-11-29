"""Stage 3: splits our SBU-BBL Elsevier copy by the licence Crossref declares for each article's DOI (the original copy is NOT touched). Writes datasets/elsevier-cc/{commercial,noncommercial,unresolved}/<file> with the added columns `licence_class` and `licence_urls`, plus datasets/elsevier-cc/COUNTS.json."""
import os, re, json, gzip, time, random, shutil, collections
import pyarrow.parquet as pq, pyarrow as pa
from huggingface_hub import HfApi, hf_hub_download
R = 'Middle-child/moby-public-assets'; SRC = 'datasets/elsevier-third-party/SBU-BBL_Elsevier-OpenAccess/data'; DEST = 'datasets/elsevier-cc'; a = HfApi(); W = '/tmp/sbusplit'
def retry(fn, *args, **kw):
    for t in range(10):
        try: return fn(*args, **kw)
        except Exception: time.sleep(min(300, 10 * 2 ** t) + random.random() * 10)
    raise SystemExit('gave up')
cls = {}; urls = {}
for i in range(20):
    for l in gzip.open(retry(hf_hub_download, R, 'reports/sbu_licence/crossref_shard%02d.jsonl.gz' % i, repo_type='dataset'), 'rt'):
        if not l.strip(): continue
        r = json.loads(l); cls[r['doi']] = r['class']; urls[r['doi']] = ';'.join(x['url'] for x in r['licences'])
print('Crossref answers', len(cls), flush=True)
shutil.rmtree(W, ignore_errors=True); os.makedirs(W + '/stage'); files = sorted(f.path for f in a.list_repo_tree(R, path_in_repo=SRC, repo_type='dataset') if f.path.endswith('.parquet')); C = collections.Counter()
for p in files:
    lp = retry(hf_hub_download, R, p, repo_type='dataset', local_dir=W + '/dl'); t = pq.read_table(lp); os.remove(lp); fn = t.column('filename').to_pylist(); keys = []
    for f in fn:
        m = re.search(r'_(10\.\d{4,9})_(.+)\.xml$', f or ''); keys.append((m.group(1) + '/' + m.group(2)).lower() if m else '')
    c = [cls.get(k, 'unresolved') if k else 'unresolved' for k in keys]; c = ['unresolved' if x in ('none', 'other') else x for x in c]; C.update(c)
    for k in ('commercial', 'noncommercial', 'unresolved'):
        idx = [i for i, x in enumerate(c) if x == k]
        if not idx: continue
        t2 = t.take(pa.array(idx)).append_column('licence_class', pa.array([k] * len(idx))).append_column('licence_urls', pa.array([urls.get(keys[i], '') for i in idx]))
        os.makedirs('%s/stage/%s' % (W, k), exist_ok=True); pq.write_table(t2, '%s/stage/%s/%s' % (W, k, os.path.basename(p)), compression='zstd')
json.dump(dict(C), open(W + '/stage/COUNTS.json', 'w')); print(dict(C), flush=True)
retry(a.upload_folder, repo_id=R, repo_type='dataset', folder_path=W + '/stage', path_in_repo=DEST, commit_message='SBU-BBL Elsevier copy split by Crossref licence')
print('SPLIT DONE', dict(C), flush=True)
