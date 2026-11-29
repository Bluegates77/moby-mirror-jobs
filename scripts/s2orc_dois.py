"""Stage 1 (read only): DOIs of S2ORC papers that have no licence in S2ORC's own field and no PubMed Central or arXiv id. One shard of SHARDS; writes reports/s2orc_licence/none_dois_shardNN.txt.gz. Env: SHARD, SHARDS, HF_TOKEN, OUT_LOCAL (test: write here, no upload)."""
import os, json, gzip, time, random
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem
SHARD = int(os.environ['SHARD']); SHARDS = int(os.environ['SHARDS']); R = 'Middle-child/moby-public-assets'; SRC = 'datasets/s2orc-full-third-party'
a = HfApi(); fs = HfFileSystem()
files = sorted(f.path for f in a.list_repo_tree(R, path_in_repo=SRC, repo_type='dataset') if f.path.endswith('.parquet'))
mine = [p for i, p in enumerate(files) if i % SHARDS == SHARD]
def j(x):
    if isinstance(x, str):
        try: return json.loads(x)
        except Exception: return {}
    return x or {}
out = os.environ.get('OUT_LOCAL') or '/tmp/none_dois.txt.gz'; n = 0
def doifile(p):
    """One parquet file; retried with a growing wait when Hugging Face answers 429 (too many requests) or the connection drops."""
    for t in range(12):
        try:
            res = []; pf = pq.ParquetFile(fs.open('datasets/' + R + '/' + p, 'rb'))
            for g in range(pf.num_row_groups):
                for r in pf.read_row_group(g, columns=['external_ids', 'source']).to_pylist():
                    e = j(r['external_ids']); s = j(r['source']); oa = j(s.get('open_access')) if isinstance(s, dict) else {}
                    lic = (oa.get('license') or '') if isinstance(oa, dict) else ''
                    if lic or e.get('pubmedcentral') or e.get('arxiv') or not e.get('doi'): continue
                    res.append(str(e['doi']).lower().strip())
            return res
        except Exception as ex:
            w = min(300, 10 * 2 ** t) + random.random() * 10; print('retry', p[-20:], str(ex)[:80], 'in %.0fs' % w, flush=True); time.sleep(w)
    raise SystemExit('gave up on ' + p)
time.sleep(random.random() * 60 + SHARD * 3)
with gzip.open(out, 'wt') as o:
    for p in mine:
        for d in doifile(p): o.write(d + '\n'); n += 1
print('DOIs', n, flush=True)
if not os.environ.get('OUT_LOCAL'):
    a.upload_file(path_or_fileobj=out, path_in_repo='reports/s2orc_licence/none_dois_shard%02d.txt.gz' % SHARD, repo_id=R, repo_type='dataset', commit_message='S2ORC unlicensed DOIs shard %d' % SHARD)
