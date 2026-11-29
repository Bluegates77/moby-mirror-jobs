"""Extra licence sources for the unresolved S2ORC papers (copies only, deletes nothing).
MODE=lookup (one shard of SHARDS): Europe PMC licence by DOI (batches of 40, free) for every DOI Crossref found no CC licence for, and DataCite rights for the DOIs Crossref did not know. Reads reports/s2orc_licence/crossref2_shardNN.jsonl.gz, writes reports/s2orc_licence/extra_shardNN.jsonl.gz rows {doi, source, licence}.
MODE=split: copies the unresolved S2ORC papers that now have a CC licence into datasets/s2orc-cc-more/{commercial,noncommercial}/<file> (columns licence_class, licence_source, licence_found) and writes COUNTS.json.
Env: MODE, SHARD, SHARDS, HF_TOKEN."""
import os, re, json, gzip, time, random, shutil, collections, urllib.request, urllib.parse, urllib.error
from huggingface_hub import HfApi, hf_hub_download
R = 'Middle-child/moby-public-assets'; MODE = os.environ.get('MODE', 'lookup'); a = HfApi(); UA = {'User-Agent': 'moby-open-access-check (checks the Creative Commons licence recorded for public papers)'}
def retry(fn, *args, **kw):
    for t in range(10):
        try: return fn(*args, **kw)
        except Exception: time.sleep(min(300, 10 * 2 ** t) + random.random() * 10)
    raise SystemExit('gave up')
def jget(u):
    for t in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=90) as r: return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            time.sleep(min(300, float(e.headers.get('Retry-After') or 0) or 5 * 2 ** t))
        except Exception: time.sleep(min(120, 5 * 2 ** t))
    return None
def klass(l):
    l = (l or '').lower().replace('_', '-').replace(' ', '-')
    if re.search(r'(^|-)nc($|-)', l): return 'noncommercial' if l.startswith('cc') else ''
    return 'commercial' if re.match(r'^(cc-?by(-sa|-nd)?(-\d(\.\d)?)?|cc0.*|cc-?zero.*|pd|public-?domain)$', l) else ''
if MODE == 'lookup':
    SHARD = int(os.environ['SHARD']); SHARDS = int(os.environ['SHARDS']); todo = []; nocr = []
    for i in range(20):
        for l in gzip.open(retry(hf_hub_download, R, 'reports/s2orc_licence/crossref2_shard%02d.jsonl.gz' % i, repo_type='dataset'), 'rt'):
            if not l.strip(): continue
            r = json.loads(l)
            if r['class'] in ('commercial', 'noncommercial'): continue
            (todo if r['in_crossref'] else nocr).append(r['doi'])
    todo = sorted(todo); nocr = sorted(nocr); mine = [d for i, d in enumerate(todo) if i % SHARDS == SHARD]; mine2 = [d for i, d in enumerate(nocr) if i % SHARDS == SHARD]
    print('Europe PMC lookups', len(mine), 'DataCite lookups', len(mine2), flush=True); out = '/tmp/extra.jsonl.gz'; n = 0
    with gzip.open(out, 'wt') as o:
        for i in range(0, len(mine), 40):
            b = mine[i:i + 40]; q = ' OR '.join('DOI:"%s"' % d for d in b)
            d = jget('https://www.ebi.ac.uk/europepmc/webservices/rest/search?format=json&resultType=core&pageSize=100&query=' + urllib.parse.quote(q))
            for x in ((d or {}).get('resultList') or {}).get('result', []):
                if x.get('doi') and x.get('license'): o.write(json.dumps(dict(doi=x['doi'].lower(), source='europepmc', licence=x['license'])) + '\n'); n += 1
            time.sleep(0.3)
            if (i // 40) % 50 == 0: print(i, 'of', len(mine), 'found', n, flush=True)
        for dd in mine2:
            d = jget('https://api.datacite.org/dois/' + urllib.parse.quote(dd, safe='/'))
            for x in (((d or {}).get('data') or {}).get('attributes') or {}).get('rightsList') or []:
                lic = x.get('rightsIdentifier') or x.get('rights') or ''
                if klass(lic): o.write(json.dumps(dict(doi=dd, source='datacite', licence=lic)) + '\n'); n += 1; break
            time.sleep(0.2)
    retry(a.upload_file, path_or_fileobj=out, path_in_repo='reports/s2orc_licence/extra_shard%02d.jsonl.gz' % SHARD, repo_id=R, repo_type='dataset', commit_message='extra licence sources shard %d' % SHARD); print('LOOKUP DONE found', n, flush=True)
else:
    import pyarrow.parquet as pq, pyarrow as pa
    found = {}
    for i in range(20):
        for l in gzip.open(retry(hf_hub_download, R, 'reports/s2orc_licence/extra_shard%02d.jsonl.gz' % i, repo_type='dataset'), 'rt'):
            if l.strip():
                r = json.loads(l)
                if klass(r['licence']): found[r['doi']] = (klass(r['licence']), r['source'], r['licence'])
    print('papers with a CC licence from Europe PMC or DataCite', len(found), flush=True)
    W = '/tmp/extrasplit'; shutil.rmtree(W, ignore_errors=True); os.makedirs(W + '/stage'); C = collections.Counter(); last = 0
    files = sorted(f.path for f in a.list_repo_tree(R, path_in_repo='datasets/s2orc-cc/unresolved', repo_type='dataset') if f.path.endswith('.parquet'))
    def size(d): return sum(os.path.getsize(os.path.join(q, f)) for q, _, fs in os.walk(d) for f in fs)
    def flush():
        global last
        if size(W + '/stage') == 0: return
        w = 60 - (time.time() - last)
        if w > 0: time.sleep(w)
        retry(a.upload_folder, repo_id=R, repo_type='dataset', folder_path=W + '/stage', path_in_repo='datasets/s2orc-cc-more', commit_message='S2ORC papers with a CC licence from Europe PMC or DataCite'); shutil.rmtree(W + '/stage'); os.makedirs(W + '/stage'); last = time.time()
    for p in files:
        lp = retry(hf_hub_download, R, p, repo_type='dataset', local_dir=W + '/dl'); t = pq.read_table(lp); os.remove(lp); keys = []
        for e in t.column('external_ids').to_pylist():
            try: e = json.loads(e) if isinstance(e, str) else e
            except Exception: e = {}
            keys.append(str((e or {}).get('doi') or '').lower().strip())
        for k in ('commercial', 'noncommercial'):
            idx = [i for i, d in enumerate(keys) if d in found and found[d][0] == k]
            if not idx: continue
            C[k] += len(idx); t2 = t.take(pa.array(idx)).append_column('licence_class', pa.array([k] * len(idx))).append_column('licence_source', pa.array([found[keys[i]][1] for i in idx])).append_column('licence_found', pa.array([found[keys[i]][2] for i in idx]))
            os.makedirs('%s/stage/%s' % (W, k), exist_ok=True); pq.write_table(t2, '%s/stage/%s/%s' % (W, k, os.path.basename(p)), compression='zstd')
        if size(W + '/stage') > 4e9: flush()
    json.dump(dict(C), open(W + '/stage/COUNTS.json', 'w')); flush(); print('EXTRA SPLIT DONE', dict(C), flush=True)
