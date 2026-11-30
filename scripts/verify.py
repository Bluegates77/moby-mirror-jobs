"""Licence verification of every paper we hold (read only; changes nothing). One shard of SHARDS of the "units" (files of our collections).
Votes per paper (each source answers commercial CC, non-commercial CC, or silent): Crossref (publisher), Europe PMC (article XML), DOAJ journal list (journal's own declaration, by ISSN from Crossref), DataCite (for DOIs Crossref does not know), HAL (repository, from reports/hal/hal_cc.jsonl.gz), and the licence we recorded (OpenAlex or S2ORC field = ONE aggregator vote).
Rule: yes = votes for the majority class (tie: non-commercial); no = votes for the other CC class. tier = uncertain if yes = 0; verified if yes >= 2 and yes >= 2*no; single if yes = 1 and no = 0; else disagree. class_used = the strictest class any source names (non-commercial beats commercial).
Units: our PDF paper metadata (datasets/oa-papers-*/*/metadata/*.jsonl.gz), S2ORC split (datasets/s2orc-cc/{commercial,noncommercial}/*.parquet), Elsevier split (datasets/elsevier-cc/{commercial,noncommercial}/*.parquet; Crossref vote taken from its recorded class). PMC papers are not queried: their own article XML is the evidence.
Output: reports/verify/verdict_shardNN_partK.jsonl.gz and reports/verify/progress_shardNN.json (resumable). Env: SHARD, SHARDS, HF_TOKEN, LIMIT_UNITS (test), LIMIT_DOIS (test), DRY=1."""
import os, re, io, csv, json, gzip, time, random, collections, urllib.request, urllib.parse, urllib.error
from concurrent.futures import ThreadPoolExecutor
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
R = 'Middle-child/moby-public-assets'; SHARD = int(os.environ['SHARD']); SHARDS = int(os.environ['SHARDS']); DRY = os.environ.get('DRY') == '1'; a = HfApi(); T0 = time.time(); BATCH = 40
UA = {'User-Agent': 'moby-open-access-check (verifies recorded Creative Commons licences)'}
def retry(fn, *args, **kw):
    for t in range(10):
        try: return fn(*args, **kw)
        except Exception: time.sleep(min(300, 10 * 2 ** t) + random.random() * 10)
    raise SystemExit('gave up')
def cls(s):
    s = (s or '').lower().strip()
    m = re.search(r'creativecommons\.org/licenses/(by(?:-nc)?(?:-nd|-sa)?)/', s)
    if m: return 'noncommercial' if 'nc' in m.group(1) else 'commercial'
    if 'creativecommons.org/publicdomain/zero' in s: return 'commercial'
    t = re.sub(r'[^a-z0-9]', '', s)
    if t.startswith('ccbync'): return 'noncommercial'
    if t.startswith('ccby') or t.startswith('cc0') or t in ('publicdomain', 'pd', 'cczero'): return 'commercial'
    return ''
def jget(u, tries=8):
    for t in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=90) as r: return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            time.sleep(min(300, float(e.headers.get('Retry-After') or 0) or 5 * 2 ** t))
        except Exception: time.sleep(min(120, 5 * 2 ** t))
    return None
def decide(votes):
    named = {s: c for s, c in votes.items() if c}
    if not named: return 'uncertain', 0, 0, ''
    cnt = collections.Counter(named.values()); maj = 'noncommercial' if cnt['noncommercial'] >= cnt['commercial'] else 'commercial'
    yes = cnt[maj]; no = sum(v for k, v in cnt.items() if k != maj); used = 'noncommercial' if cnt['noncommercial'] else 'commercial'
    tier = 'verified' if yes >= 2 and yes >= 2 * no else ('single' if yes == 1 and no == 0 else 'disagree')
    return tier, yes, no, used
# DOAJ journal list and HAL list (reference tables)
raw = urllib.request.urlopen(urllib.request.Request('https://doaj.org/csv', headers=UA), timeout=300).read().decode('utf-8', 'replace'); rd = csv.DictReader(io.StringIO(raw)); lc = [c for c in (rd.fieldnames or []) if c.strip().lower() == 'journal license'][:1]; ic = [c for c in (rd.fieldnames or []) if 'issn' in c.lower()]; DOAJ = {}
for r in rd:
    l = (r.get(lc[0], '') if lc else '').upper().replace('-', ' ')
    k = 'noncommercial' if ('NC' in l.split()) else ('commercial' if l.startswith('CC BY') or l.startswith('CC0') else '')
    if k:
        for c in ic:
            v = (r.get(c) or '').strip().upper()
            if v: DOAJ[v] = k
print('DOAJ journals with a CC licence', len(DOAJ), flush=True)
HAL = {}
try:
    for l in gzip.open(hf_hub_download(R, 'reports/hal/hal_cc.jsonl.gz', repo_type='dataset'), 'rt'):
        x = json.loads(l); d = (x.get('doiId_s') or '').lower()
        if d: HAL[d] = cls(x.get('licence_s'))
except Exception: pass
print('HAL licences by DOI', len(HAL), flush=True)
# units
units = []
for top in sorted(f.path for f in a.list_repo_tree(R, path_in_repo='datasets', repo_type='dataset') if f.path.startswith('datasets/oa-papers-')):
    try:
        for h in a.list_repo_tree(R, path_in_repo=top, repo_type='dataset'):
            try: units += [('A', x.path) for x in a.list_repo_tree(R, path_in_repo=h.path + '/metadata', repo_type='dataset') if x.path.endswith('.jsonl.gz')]
            except Exception: pass
    except Exception: pass
for top, kind in (('datasets/s2orc-cc/commercial', 'B'), ('datasets/s2orc-cc/noncommercial', 'B'), ('datasets/elsevier-cc/commercial', 'C'), ('datasets/elsevier-cc/noncommercial', 'C')):
    try: units += [(kind, x.path) for x in a.list_repo_tree(R, path_in_repo=top, repo_type='dataset') if x.path.endswith('.parquet')]
    except Exception: pass
units = sorted(set(units)); mine = [u for i, u in enumerate(units) if i % SHARDS == SHARD]
if os.environ.get('LIMIT_UNITS'): mine = mine[:int(os.environ['LIMIT_UNITS'])]
prog_path = 'reports/verify/progress_shard%02d.json' % SHARD
try: prog = json.load(open(hf_hub_download(R, prog_path, repo_type='dataset', force_download=True)))
except Exception: prog = dict(done=[], parts=0)
todo = [u for u in mine if u[1] not in prog['done']]; print('units total', len(units), 'mine', len(mine), 'to do', len(todo), flush=True)
def rows_of(kind, path):
    out = []
    if kind == 'A':
        for l in gzip.open(retry(hf_hub_download, R, path, repo_type='dataset'), 'rt'):
            if l.strip():
                x = json.loads(l); d = re.sub(r'^https?://(dx\.)?doi\.org/', '', str(x.get('doi') or '').lower())
                if d: out.append((d, path.split('/')[1], cls(x.get('licence')), ''))
    else:
        t = pq.read_table(retry(hf_hub_download, R, path, repo_type='dataset'), columns=['external_ids', 'licence', 'licence_source'] if kind == 'B' else ['filename', 'licence_class'])
        if kind == 'B':
            for e, lic in zip(t.column('external_ids').to_pylist(), t.column('licence').to_pylist()):
                try: e = json.loads(e) if isinstance(e, str) else e
                except Exception: e = {}
                d = str((e or {}).get('doi') or '').lower().strip()
                if d: out.append((d, 's2orc-cc', cls(lic), ''))
        else:
            for f, lcl in zip(t.column('filename').to_pylist(), t.column('licence_class').to_pylist()):
                m = re.search(r'_(10\.\d{4,9})_(.+)\.xml$', f or '')
                if m: out.append(((m.group(1) + '/' + m.group(2)).lower(), 'elsevier-cc', '', lcl or ''))
    return out
def crossref(batch):
    u = 'https://api.crossref.org/works?rows=%d&select=DOI,license,ISSN&filter=%s' % (len(batch), ','.join('doi:' + urllib.parse.quote(d, safe='') for d in batch)); d = jget(u); res = {}
    for x in ((d or {}).get('message') or {}).get('items', []): res[x['DOI'].lower()] = (next((cls(l.get('URL')) for l in x.get('license') or [] if l.get('content-version') in ('vor', 'unspecified') and cls(l.get('URL'))), ''), x.get('ISSN') or [])
    time.sleep(0.3); return res, d is not None
def epmc(batch):
    q = ' OR '.join('DOI:"%s"' % d for d in batch); d = jget('https://www.ebi.ac.uk/europepmc/webservices/rest/search?format=json&resultType=core&pageSize=100&query=' + urllib.parse.quote(q)); res = {}
    for x in ((d or {}).get('resultList') or {}).get('result', []):
        if x.get('doi') and x.get('license'): res[x['doi'].lower()] = cls(x['license'])
    time.sleep(0.3); return res
def datacite(doi):
    d = jget('https://api.datacite.org/dois/' + urllib.parse.quote(doi, safe='/'), 3); time.sleep(0.2)
    for x in (((d or {}).get('data') or {}).get('attributes') or {}).get('rightsList') or []:
        c = cls(x.get('rightsIdentifier') or x.get('rightsUri') or x.get('rights'))
        if c: return c
    return ''
buf = []; C = collections.Counter(); last_up = time.time(); pool = ThreadPoolExecutor(2)
def flush(final=False):
    global buf, last_up
    if not buf and not final: return
    if DRY: print('DRY: would upload', len(buf), 'verdicts', flush=True); buf = []; return
    prog['parts'] += 1; name = 'reports/verify/verdict_shard%02d_part%03d.jsonl.gz' % (SHARD, prog['parts'])
    with gzip.open('/tmp/v.jsonl.gz', 'wt') as o:
        for r in buf: o.write(json.dumps(r) + '\n')
    retry(a.upload_file, path_or_fileobj='/tmp/v.jsonl.gz', path_in_repo=name, repo_id=R, repo_type='dataset', commit_message='verification verdicts shard %d' % SHARD)
    json.dump(prog, open('/tmp/p.json', 'w')); retry(a.upload_file, path_or_fileobj='/tmp/p.json', path_in_repo=prog_path, repo_id=R, repo_type='dataset', commit_message='verification progress shard %d' % SHARD); buf = []; last_up = time.time()
for kind, path in todo:
    if time.time() - T0 > 320 * 60: print('time limit: stopping, re-run to resume', flush=True); break
    rows = rows_of(kind, path); seen = {}
    for d, coll, rec, crec in rows: seen.setdefault(d, (coll, rec, crec))
    if os.environ.get('LIMIT_DOIS'): seen = dict(list(seen.items())[:int(os.environ['LIMIT_DOIS'])])
    dois = sorted(seen)
    for i in range(0, len(dois), BATCH):
        b = dois[i:i + BATCH]; f1 = pool.submit(crossref, b); f2 = pool.submit(epmc, b); (cr, ok), ep = f1.result(), f2.result()
        for d in b:
            coll, rec, crec = seen[d]; votes = {}
            if d in cr: votes['crossref'] = cr[d][0]; votes['doaj'] = next((DOAJ[s.upper()] for s in cr[d][1] if s.upper() in DOAJ), '')
            elif ok: votes['datacite'] = datacite(d) if kind != 'C' else ''
            if crec: votes['crossref'] = crec
            if d in ep: votes['europepmc'] = ep[d]
            if d in HAL: votes['hal'] = HAL[d]
            if rec: votes['recorded'] = rec
            tier, yes, no, used = decide(votes); C[tier] += 1
            buf.append(dict(doi=d, collection=coll, tier=tier, yes=yes, no=no, class_used=used, votes={k: v for k, v in votes.items() if v}))
    prog['done'].append(path); print(path.split('/')[-1], 'rows', len(dois), dict(C), flush=True)
    if time.time() - last_up > 40 * 60: flush()
flush(True); print('VERIFY SHARD DONE', dict(C), flush=True)
