"""Index of the DOIs of everything we hold (so a new source can be checked for duplicates). Read only.
MODE=s2orc (one shard of SHARDS of the S2ORC parquet files) -> reports/holdings/s2orc_shardNN.txt.gz
MODE=meta -> reports/holdings/meta_dois.txt.gz from: PMC metadata (commercial and non-commercial), our PDF paper metadata (all oa-papers-* folders), the Elsevier copy DOI list, the Elsevier official corpus, preprints/arXiv index files where a DOI column exists.
Env: MODE, SHARD, SHARDS, HF_TOKEN."""
import os, re, json, gzip, time, random, zipfile
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem, hf_hub_download
R = 'Middle-child/moby-public-assets'; MODE = os.environ['MODE']; a = HfApi()
def retry(fn, *args, **kw):
    for t in range(10):
        try: return fn(*args, **kw)
        except Exception: time.sleep(min(300, 10 * 2 ** t) + random.random() * 10)
    raise SystemExit('gave up')
def fetch(path):
    """One GET per file (no HEAD), token from HF_TOKEN, waits as long as the Hub asks on 429."""
    import urllib.request, urllib.error
    u = 'https://huggingface.co/datasets/%s/resolve/main/%s' % (R, path)
    for t in range(14):
        try:
            rq = urllib.request.Request(u, headers={'Authorization': 'Bearer ' + os.environ.get('HF_TOKEN', ''), 'User-Agent': 'moby-holdings-index'})
            with urllib.request.urlopen(rq, timeout=120) as r: return r.read()
        except urllib.error.HTTPError as e:
            time.sleep(min(300, float(e.headers.get('Retry-After') or 0) or 5 * 2 ** min(t, 6)) + random.random() * 5)
        except Exception: time.sleep(min(120, 5 * 2 ** min(t, 5)))
    raise SystemExit('gave up on ' + path)
norm = lambda d: re.sub(r'^https?://(dx\.)?doi\.org/', '', str(d or '').strip().lower())
if MODE == 's2orc':
    SHARD = int(os.environ['SHARD']); SHARDS = int(os.environ['SHARDS']); fs = HfFileSystem(); n = 0
    if a.file_exists(R, 'reports/holdings/s2orc_shard%02d.txt.gz' % SHARD, repo_type='dataset'): print('already done'); raise SystemExit(0)
    files = sorted(f.path for f in a.list_repo_tree(R, path_in_repo='datasets/s2orc-full-third-party', repo_type='dataset') if f.path.endswith('.parquet')); mine = [p for i, p in enumerate(files) if i % SHARDS == SHARD]
    time.sleep(random.random() * 60 + SHARD * 3)
    with gzip.open('/tmp/s2.txt.gz', 'wt') as o:
        for p in mine:
            for t in range(12):
                try:
                    pf = pq.ParquetFile(fs.open('datasets/' + R + '/' + p, 'rb')); res = []
                    for g in range(pf.num_row_groups):
                        for e in pf.read_row_group(g, columns=['external_ids']).column('external_ids').to_pylist():
                            try: e = json.loads(e) if isinstance(e, str) else e
                            except Exception: e = {}
                            d = norm((e or {}).get('doi'))
                            if d: res.append(d)
                    break
                except Exception: res = []; time.sleep(min(300, 10 * 2 ** t) + random.random() * 10)
            for d in res: o.write(d + '\n'); n += 1
    print('S2ORC DOIs', n, flush=True); retry(a.upload_file, path_or_fileobj='/tmp/s2.txt.gz', path_in_repo='reports/holdings/s2orc_shard%02d.txt.gz' % SHARD, repo_id=R, repo_type='dataset', commit_message='holdings DOIs, S2ORC shard %d' % SHARD)
elif MODE == 'meta':
    SHARD = int(os.environ['SHARD']); SHARDS = int(os.environ['SHARDS']); out = set(); metas = []
    if a.file_exists(R, 'reports/holdings/meta_shard%02d.txt.gz' % SHARD, repo_type='dataset'): print('already done'); raise SystemExit(0)
    for top in ('datasets/pmc-oa-commercial-use', 'datasets/pmc-oa-noncommercial-use'):
        try: metas += [f.path for f in a.list_repo_tree(R, path_in_repo=top + '/metadata', repo_type='dataset') if f.path.endswith('.jsonl.gz')]
        except Exception: pass
    for top in [f.path for f in a.list_repo_tree(R, path_in_repo='datasets', repo_type='dataset') if f.path.startswith('datasets/oa-papers-')]:
        try:
            for h in a.list_repo_tree(R, path_in_repo=top, repo_type='dataset'):
                try: metas += [x.path for x in a.list_repo_tree(R, path_in_repo=h.path + '/metadata', repo_type='dataset') if x.path.endswith('.jsonl.gz')]
                except Exception: pass
        except Exception: pass
    metas = sorted(set(metas)); mine = [m for i, m in enumerate(metas) if i % SHARDS == SHARD]; print('metadata files', len(metas), 'mine', len(mine), flush=True); time.sleep(random.random() * 30 + SHARD)
    for p in mine:
        for l in gzip.decompress(fetch(p)).decode('utf8', 'replace').splitlines():
            if l.strip():
                try: d = norm(json.loads(l).get('doi'))
                except Exception: d = ''
                if d: out.add(d)
    print('meta DOIs', len(out), flush=True)
    with gzip.open('/tmp/meta.txt.gz', 'wt') as o: o.write('\n'.join(sorted(out)) + '\n')
    retry(a.upload_file, path_or_fileobj='/tmp/meta.txt.gz', path_in_repo='reports/holdings/meta_shard%02d.txt.gz' % SHARD, repo_id=R, repo_type='dataset', commit_message='holdings DOIs, metadata shard %d' % SHARD)
else:
    out = set()
    try:
        for l in gzip.open(retry(hf_hub_download, R, 'reports/sbu_licence/dois.txt.gz', repo_type='dataset'), 'rt'):
            if l.strip(): out.add(l.strip().lower())
    except SystemExit: pass
    try:
        z = zipfile.ZipFile(retry(hf_hub_download, R, 'datasets/elsevier-oa-cc-by/json.zip', repo_type='dataset'))
        for nme in z.namelist():
            if nme.endswith('.json'):
                d = norm((json.loads(z.read(nme)).get('metadata') or {}).get('doi'))
                if d: out.add(d)
    except SystemExit: pass
    print('extra DOIs', len(out), flush=True)
    with gzip.open('/tmp/extra.txt.gz', 'wt') as o: o.write('\n'.join(sorted(out)) + '\n')
    retry(a.upload_file, path_or_fileobj='/tmp/extra.txt.gz', path_in_repo='reports/holdings/meta_extra.txt.gz', repo_id=R, repo_type='dataset', commit_message='holdings DOIs, Elsevier lists')
