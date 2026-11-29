"""Audit (read only): how often does the licence we recorded for a paper agree with what Crossref declares? Takes a random sample of the papers in datasets/oa-papers-commercial*/ (the licence there comes from OpenAlex), asks Crossref (batches of 40, free, no key) and counts agree / disagree / Crossref silent per host. Writes reports/licence_audit/audit_shardNN.json. Env: SHARD, SHARDS, HF_TOKEN, SAMPLE (papers per shard, default 2000)."""
import os, re, json, gzip, time, random, urllib.request, urllib.parse, urllib.error, collections
from huggingface_hub import HfApi, hf_hub_download
R = 'Middle-child/moby-public-assets'; SHARD = int(os.environ['SHARD']); SHARDS = int(os.environ['SHARDS']); N = int(os.environ.get('SAMPLE', '2000')); a = HfApi(); random.seed(1000 + SHARD)
def retry(fn, *args, **kw):
    for t in range(10):
        try: return fn(*args, **kw)
        except Exception: time.sleep(min(300, 10 * 2 ** t) + random.random() * 10)
    raise SystemExit('gave up')
files = sorted(f.path for f in a.list_repo_tree(R, path_in_repo='datasets', repo_type='dataset') if f.path.startswith('datasets/oa-papers-commercial'))
meta = []
for top in files:
    for f in a.list_repo_tree(R, path_in_repo=top, repo_type='dataset'):
        if f.path.endswith('/metadata') or '/metadata' in f.path: pass
    try:
        for h in a.list_repo_tree(R, path_in_repo=top, repo_type='dataset'):
            try: meta += [x.path for x in a.list_repo_tree(R, path_in_repo=h.path + '/metadata', repo_type='dataset') if x.path.endswith('.jsonl.gz')]
            except Exception: pass
    except Exception: pass
random.shuffle(meta); meta = meta[SHARD::SHARDS][:40]; rows = []
for p in meta:
    for l in gzip.open(retry(hf_hub_download, R, p, repo_type='dataset'), 'rt'):
        if l.strip(): rows.append(json.loads(l))
random.shuffle(rows); rows = [r for r in rows if r.get('doi')][:N]; print('papers sampled', len(rows), 'from', len(meta), 'files', flush=True)
def cls(u):
    u = (u or '').lower(); m = re.search(r'creativecommons\.org/licenses/(by(?:-nc)?(?:-nd|-sa)?)/', u) or re.search(r'creativecommons\.org/publicdomain/zero', u)
    if not m: return ''
    return 'noncommercial' if m.groups() and 'nc' in m.group(1) else 'commercial'
def ours(l):
    l = (l or '').lower()
    return 'noncommercial' if 'nc' in l else ('commercial' if l.startswith('cc') or l == 'public-domain' else '')
UA = {'User-Agent': 'moby-open-access-check (verifies recorded Creative Commons licences)'}; C = collections.defaultdict(collections.Counter)
for i in range(0, len(rows), 40):
    b = rows[i:i + 40]; dois = [re.sub(r'^https?://(dx\.)?doi\.org/', '', r['doi']).lower() for r in b]; url = 'https://api.crossref.org/works?rows=%d&select=DOI,license&filter=%s' % (len(b), ','.join('doi:' + urllib.parse.quote(d, safe='') for d in dois)); got = {}
    for t in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r: got = {x['DOI'].lower(): x.get('license') or [] for x in json.load(r)['message']['items']}; break
        except urllib.error.HTTPError as e: time.sleep(min(300, float(e.headers.get('Retry-After') or 0) or 5 * 2 ** t))
        except Exception: time.sleep(min(120, 5 * 2 ** t))
    for r, d in zip(b, dois):
        host = (r.get('host') or 'unknown')[:40]; mine = ours(r.get('licence'))
        if d not in got: C[host]['not_in_crossref'] += 1; continue
        cr = next((cls(x.get('URL')) for x in got[d] if x.get('content-version') in ('vor', 'unspecified') and cls(x.get('URL'))), '')
        C[host]['agree' if cr == mine else ('crossref_silent' if not cr else 'disagree')] += 1
    time.sleep(0.4)
os.makedirs('/tmp/audit', exist_ok=True); json.dump({h: dict(c) for h, c in C.items()}, open('/tmp/audit/a.json', 'w'))
retry(a.upload_file, path_or_fileobj='/tmp/audit/a.json', path_in_repo='reports/licence_audit/audit_shard%02d.json' % SHARD, repo_id=R, repo_type='dataset', commit_message='licence audit shard %d' % SHARD); print('AUDIT DONE', flush=True)
