"""Report only (deletes nothing): for every paper in our S2ORC copy, count by S2ORC's own open-access status and licence, and whether it is already held (PubMed Central id, arXiv id) or has a DOI. Reads only the small columns external_ids and source of each parquet file (range reads), one shard of SHARDS at a time, and writes reports/s2orc_licence/shardNN.json to our Hugging Face repo.
Env: SHARD, SHARDS, HF_TOKEN, SRC (folder, default datasets/s2orc-full-third-party)."""
import os, json, collections
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem
SHARD = int(os.environ['SHARD']); SHARDS = int(os.environ['SHARDS']); R = 'Middle-child/moby-public-assets'; SRC = os.environ.get('SRC', 'datasets/s2orc-full-third-party')
a = HfApi(); fs = HfFileSystem()
files = sorted(f.path for f in a.list_repo_tree(R, path_in_repo=SRC, repo_type='dataset') if f.path.endswith('.parquet'))
mine = [p for i, p in enumerate(files) if i % SHARDS == SHARD]; print('files', len(mine), 'of', len(files), flush=True)
C = collections.Counter(); rows = 0
def j(x):
    if isinstance(x, str):
        try: return json.loads(x)
        except Exception: return {}
    return x or {}
for n, p in enumerate(mine):
    pf = pq.ParquetFile(fs.open('datasets/' + R + '/' + p, 'rb'))
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=['external_ids', 'source']).to_pylist()
        for r in t:
            e = j(r['external_ids']); s = j(r['source']); oa = j(s.get('open_access')) if isinstance(s, dict) else {}
            lic = (oa.get('license') or 'none').lower().strip() if isinstance(oa, dict) else 'none'; st = (oa.get('status') or 'none') if isinstance(oa, dict) else 'none'
            C['%s|%s|pmc=%d|arxiv=%d|doi=%d' % (st, lic, bool(e.get('pubmedcentral')), bool(e.get('arxiv')), bool(e.get('doi')))] += 1; rows += 1
    if n % 20 == 0: print(n, 'files', rows, 'rows', flush=True)
out = '/tmp/shard.json'; json.dump(dict(shard=SHARD, files=len(mine), rows=rows, counts=C), open(out, 'w'))
a.upload_file(path_or_fileobj=out, path_in_repo='reports/s2orc_licence/shard%02d.json' % SHARD, repo_id=R, repo_type='dataset', commit_message='S2ORC licence report shard %d' % SHARD)
print('DONE', rows, 'rows', flush=True)
