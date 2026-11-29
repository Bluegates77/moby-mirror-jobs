"""Other lawful open-access copies of the papers whose publisher blocked us. Read only.
MODE=targets: from the paper list, the CC commercial-use papers whose host is a blocked publisher -> reports/altloc/targets.jsonl.gz.
MODE=scan (one shard of SHARDS of the OpenAlex works files): for each target, every open-access location OpenAlex lists (repositories, PMC mirrors, other sites) except the blocked publishers -> reports/altloc/scan_shardNN.jsonl.gz.
MODE=merge: one new paper list (same row format as the main list, address replaced by the other location) -> datasets/openalex-oa-gap/articles/to_fetch_altloc.jsonl.gz, to be fetched with pdf-papers.yml (list_path).
Env: MODE, SHARD, SHARDS, HF_TOKEN."""
import os, re, json, gzip, time, random, collections
from huggingface_hub import HfApi, hf_hub_download
R = 'Middle-child/moby-public-assets'; MODE = os.environ['MODE']; a = HfApi(); BLOCKED = ('wiley', 'springer', 'hindawi', 'taylor', 'oxford university press', 'american society of neuroradiology', 'preprints.org', 'biomed central', 'elsevier', 'multidisciplinary digital', 'sciencedirect', 'mdpi')
def retry(fn, *args, **kw):
    for t in range(10):
        try: return fn(*args, **kw)
        except Exception: time.sleep(min(300, 10 * 2 ** t) + random.random() * 10)
    raise SystemExit('gave up')
def bad(h): h = (h or '').lower(); return any(b in h for b in BLOCKED)
if MODE == 'targets':
    out = '/tmp/targets.jsonl.gz'; n = 0
    with gzip.open(out, 'wt') as o:
        for l in gzip.open(retry(hf_hub_download, R, 'datasets/openalex-oa-gap/articles/to_fetch_articles_deduplicated.jsonl.gz', repo_type='dataset'), 'rt'):
            r = json.loads(l)
            if r.get('class_') == 'comm' and bad(r.get('host')) and 'elsevier' not in (r.get('host') or '').lower() and 'multidisciplinary' not in (r.get('host') or '').lower(): o.write(l); n += 1
    print('targets', n, flush=True); retry(a.upload_file, path_or_fileobj=out, path_in_repo='reports/altloc/targets.jsonl.gz', repo_id=R, repo_type='dataset', commit_message='targets for the other-location search')
elif MODE == 'scan':
    SHARD = int(os.environ['SHARD']); SHARDS = int(os.environ['SHARDS']); W = os.environ.get('RUNNER_TEMP', '/tmp') + '/alt%d' % SHARD; T = {}
    for l in gzip.open(retry(hf_hub_download, R, 'reports/altloc/targets.jsonl.gz', repo_type='dataset'), 'rt'): r = json.loads(l); T[r['id']] = 1
    print('targets', len(T), flush=True)
    files = sorted(e.path for e in a.list_repo_tree(R, path_in_repo='datasets/openalex/data/jsonl/works', repo_type='dataset', recursive=True) if e.__class__.__name__ == 'RepoFile' and e.path.endswith('.gz')); mine = [f for i, f in enumerate(files) if i % SHARDS == SHARD]; RX = re.compile(r'^\{"id":"(https://openalex\.org/W\d+)"'); out = '/tmp/scan.jsonl.gz'; n = 0
    with gzip.open(out, 'wt') as o:
        for k, f in enumerate(mine):
            lp = retry(hf_hub_download, R, f, repo_type='dataset', local_dir=W)
            with gzip.open(lp, 'rt', encoding='utf8') as g:
                for line in g:
                    m = RX.match(line)
                    if not m or m.group(1) not in T: continue
                    try: r = json.loads(line)
                    except Exception: continue
                    alts = []
                    for loc in r.get('locations') or []:
                        s = loc.get('source') or {}; host = s.get('host_organization_name') or s.get('display_name') or ''
                        if not loc.get('is_oa') or not loc.get('pdf_url') or bad(host) or bad(loc.get('pdf_url')) or 'ncbi.nlm.nih.gov/pmc' in loc.get('pdf_url', '') or 'europepmc.org' in loc.get('pdf_url', ''): continue
                        alts.append(dict(pdf=loc['pdf_url'], landing=loc.get('landing_page_url'), licence=loc.get('license'), host=host or 'unknown', version=loc.get('version'), source_type=s.get('type')))
                    if alts: o.write(json.dumps(dict(id=m.group(1), alts=alts)) + '\n'); n += 1
            os.remove(lp)
            if k % 20 == 0: print(k, 'of', len(mine), 'found', n, flush=True)
    retry(a.upload_file, path_or_fileobj=out, path_in_repo='reports/altloc/scan_shard%02d.jsonl.gz' % SHARD, repo_id=R, repo_type='dataset', commit_message='other-location scan shard %d' % SHARD); print('SCAN DONE', n, flush=True)
else:
    T = {}
    for l in gzip.open(retry(hf_hub_download, R, 'reports/altloc/targets.jsonl.gz', repo_type='dataset'), 'rt'): r = json.loads(l); T[r['id']] = r
    out = '/tmp/to_fetch_altloc.jsonl.gz'; n = 0; C = collections.Counter(); seen = set()
    with gzip.open(out, 'wt') as o:
        for i in range(20):
            for l in gzip.open(retry(hf_hub_download, R, 'reports/altloc/scan_shard%02d.jsonl.gz' % i, repo_type='dataset'), 'rt'):
                if not l.strip(): continue
                x = json.loads(l); r = T.get(x['id'])
                if not r or x['id'] in seen: continue
                alt = sorted(x['alts'], key=lambda z: (z.get('version') != 'publishedVersion', z.get('source_type') != 'repository'))[0]; seen.add(x['id'])
                r = dict(r, pdf=alt['pdf'], landing=alt.get('landing') or r.get('landing'), host=alt['host'], licence=alt.get('licence') or r['licence'], class_=r['class_']); o.write(json.dumps(r) + '\n'); n += 1; C[alt['host'][:40]] += 1
    print('papers with another open-access copy', n, 'of', len(T), C.most_common(10), flush=True); retry(a.upload_file, path_or_fileobj=out, path_in_repo='datasets/openalex-oa-gap/articles/to_fetch_altloc.jsonl.gz', repo_id=R, repo_type='dataset', commit_message='paper list: other open-access copies')
