"""Journal-level licence for the S2ORC papers with no licence of their own (copies; deletes and changes nothing in the original folders).
Needs: Crossref answers with ISSN (reports/s2orc_licence/crossref2_shardNN.jsonl.gz) and DOAJ's journal list (doaj.org/csv, free). A paper whose journal is in DOAJ gets that journal's declared licence as WEAKER evidence ("journal-level").
Reads datasets/s2orc-cc/unresolved/*.parquet and writes datasets/s2orc-cc-journal-level/{commercial,noncommercial}/<file> with columns licence_class, journal_licence, journal_issn, plus COUNTS.json."""
import os, re, io, csv, json, gzip, time, random, shutil, collections, urllib.request
import pyarrow.parquet as pq, pyarrow as pa
from huggingface_hub import HfApi, hf_hub_download
R = 'Middle-child/moby-public-assets'; a = HfApi(); W = '/tmp/doajsplit'; DEST = 'datasets/s2orc-cc-journal-level'
def retry(fn, *args, **kw):
    for t in range(10):
        try: return fn(*args, **kw)
        except Exception: time.sleep(min(300, 10 * 2 ** t) + random.random() * 10)
    raise SystemExit('gave up')
raw = urllib.request.urlopen(urllib.request.Request('https://doaj.org/csv', headers={'User-Agent': 'moby-open-access-check (journal licence list)'}), timeout=300).read().decode('utf-8', 'replace')
rd = csv.DictReader(io.StringIO(raw)); jl = {}; cols = rd.fieldnames or []
lc = [c for c in cols if c.strip().lower() == 'journal license'] or [c for c in cols if 'licen' in c.lower() and not any(w in c.lower() for w in ('url', 'start', 'when', 'date'))][:1]; ic = [c for c in cols if 'issn' in c.lower()]
print('DOAJ columns', lc, ic, flush=True)
def klass(l):
    l = (l or '').upper().replace('-', ' ')
    if 'NC' in l.split() or ' NC' in l: return 'noncommercial'
    if l.startswith('CC BY') or l.startswith('CC0'): return 'commercial'
    return ''
for r in rd:
    k = klass(r.get(lc[0], '')) if lc else ''
    if not k: continue
    for c in ic:
        v = (r.get(c) or '').strip().upper()
        if v: jl[v] = (k, r.get(lc[0]))
print('DOAJ journals with a CC licence by ISSN', len(jl), flush=True)
doi = {}
for i in range(20):
    for l in gzip.open(retry(hf_hub_download, R, 'reports/s2orc_licence/crossref2_shard%02d.jsonl.gz' % i, repo_type='dataset'), 'rt'):
        if not l.strip(): continue
        r = json.loads(l)
        for s in r.get('issn') or []:
            if s.upper() in jl: doi[r['doi']] = (s.upper(),) + jl[s.upper()]; break
print('papers with a journal-level licence', len(doi), flush=True)
shutil.rmtree(W, ignore_errors=True); os.makedirs(W + '/stage'); C = collections.Counter(); files = sorted(f.path for f in a.list_repo_tree(R, path_in_repo='datasets/s2orc-cc/unresolved', repo_type='dataset') if f.path.endswith('.parquet')); last = 0
def size(d): return sum(os.path.getsize(os.path.join(q, f)) for q, _, fs in os.walk(d) for f in fs)
def flush():
    global last
    if size(W + '/stage') == 0: return
    w = 60 - (time.time() - last)
    if w > 0: time.sleep(w)
    retry(a.upload_folder, repo_id=R, repo_type='dataset', folder_path=W + '/stage', path_in_repo=DEST, commit_message='S2ORC papers with a journal-level licence (DOAJ)'); shutil.rmtree(W + '/stage'); os.makedirs(W + '/stage'); last = time.time()
for p in files:
    lp = retry(hf_hub_download, R, p, repo_type='dataset', local_dir=W + '/dl'); t = pq.read_table(lp); os.remove(lp); ex = t.column('external_ids').to_pylist(); keys = []
    for e in ex:
        try: e = json.loads(e) if isinstance(e, str) else e
        except Exception: e = {}
        keys.append(str((e or {}).get('doi') or '').lower().strip())
    for k in ('commercial', 'noncommercial'):
        idx = [i for i, d in enumerate(keys) if d in doi and doi[d][1] == k]
        if not idx: continue
        C[k] += len(idx); t2 = t.take(pa.array(idx)).append_column('licence_class', pa.array(['journal-level-' + k] * len(idx))).append_column('journal_licence', pa.array([doi[keys[i]][2] for i in idx])).append_column('journal_issn', pa.array([doi[keys[i]][0] for i in idx]))
        os.makedirs('%s/stage/%s' % (W, k), exist_ok=True); pq.write_table(t2, '%s/stage/%s/%s' % (W, k, os.path.basename(p)), compression='zstd')
    if size(W + '/stage') > 4e9: flush()
json.dump(dict(C), open(W + '/stage/COUNTS.json', 'w')); flush(); print('DOAJ SPLIT DONE', dict(C), flush=True)
