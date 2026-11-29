"""Stage 2 (read only): looks the DOIs from stage 1 up in our OpenAlex works copy and writes the licence OpenAlex records for each (best_oa_location.license, oa_status, type, host). One shard of SHARDS of the works files; writes reports/s2orc_licence/oa_shardNN.jsonl.gz. Env: SHARD, SHARDS, HF_TOKEN, LIMIT (test), DOI_LOCAL (test: a local gz of DOIs, no upload)."""
import os, re, json, gzip, time, random, collections, multiprocessing as mp
from huggingface_hub import HfApi, hf_hub_download
R = 'Middle-child/moby-public-assets'; SHARD = int(os.environ['SHARD']); SHARDS = int(os.environ['SHARDS']); LIMIT = int(os.environ.get('LIMIT', '0')); W = os.environ.get('RUNNER_TEMP', '/tmp') + '/oal%d' % SHARD
a = HfApi(token=os.environ.get('HF_TOKEN'))
def get(i):
    for t in range(12):
        try: return hf_hub_download(R, 'reports/s2orc_licence/none_dois_shard%02d.txt.gz' % i, repo_type='dataset')
        except Exception: time.sleep(min(300, 10 * 2 ** t) + random.random() * 10)
    raise SystemExit('no DOI list %d' % i)
paths = [os.environ['DOI_LOCAL']] if os.environ.get('DOI_LOCAL') else [get(i) for i in range(20)]
DOIS = set()
for p in paths:
    with gzip.open(p, 'rt') as f: DOIS.update(x.strip() for x in f)
print('DOIs to find', len(DOIS), flush=True)
RX = re.compile(r'"doi":"https://doi\.org/([^"]+)"')
def one(path):
    for t in range(12):
        try: local = hf_hub_download(R, path, repo_type='dataset', local_dir=W + '/dl', token=os.environ.get('HF_TOKEN')); break
        except Exception as ex:
            w = min(300, 10 * 2 ** t) + random.random() * 10; print('retry', path[-30:], str(ex)[:80], flush=True); time.sleep(w)
    out = []
    with gzip.open(local, 'rt', encoding='utf8') as g:
        for line in g:
            m = RX.search(line)
            if not m or m.group(1).lower() not in DOIS: continue
            try: r = json.loads(line)
            except Exception: continue
            oa = r.get('open_access') or {}; b = r.get('best_oa_location') or {}; s = b.get('source') or {}
            out.append(dict(doi=m.group(1).lower(), licence=b.get('license'), is_oa=oa.get('is_oa'), oa_status=oa.get('oa_status'), type=r.get('type'), host=s.get('host_organization_name') or s.get('display_name'), pmcid=(r.get('ids') or {}).get('pmcid')))
    os.remove(local); return out
if __name__ == '__main__':
    files = sorted(e.path for e in a.list_repo_tree(R, path_in_repo='datasets/openalex/data/jsonl/works', repo_type='dataset', recursive=True) if e.__class__.__name__ == 'RepoFile' and e.path.endswith('.gz'))
    mine = [f for i, f in enumerate(files) if i % SHARDS == SHARD]
    if LIMIT: mine = mine[:LIMIT]
    os.makedirs(W, exist_ok=True); outp = W + '/oa.jsonl.gz'; n = 0; k = 0
    with gzip.open(outp, 'wt') as o, mp.Pool(3) as pool:
        for rows in pool.imap_unordered(one, mine):
            k += 1; n += len(rows)
            for r in rows: o.write(json.dumps(r) + '\n')
            print(k, '/', len(mine), 'files, found', n, flush=True)
    if not os.environ.get('DOI_LOCAL'): a.upload_file(path_or_fileobj=outp, path_in_repo='reports/s2orc_licence/oa_shard%02d.jsonl.gz' % SHARD, repo_id=R, repo_type='dataset', commit_message='S2ORC OpenAlex licence lookup shard %d' % SHARD)
    print('DONE found', n, flush=True)
