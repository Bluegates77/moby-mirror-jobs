"""Read only: asks Crossref which licence each publisher declares for the S2ORC papers that have no licence in S2ORC or OpenAlex (and the DOIs OpenAlex did not know). Free, no key, no personal details: the request carries only a plain client name and the DOIs. One shard of SHARDS; writes reports/s2orc_licence/crossref_shardNN.jsonl.gz.
Rows: {doi, in_crossref, licences:[{url, version, delay}], class}; class = commercial / noncommercial / other / none from the first licence whose content-version is vor or unspecified (a text-mining-only licence does not count).
Crossref's public pool allows about 5 requests a second and one at a time, so each shard asks one request at a time and obeys Retry-After. Env: SHARD, SHARDS, HF_TOKEN, LIMIT (test: only this many DOIs), DOI_LOCAL, OA_LOCAL (tests)."""
import os, re, json, gzip, time, random, urllib.request, urllib.parse, urllib.error
from huggingface_hub import HfApi, hf_hub_download
R = 'Middle-child/moby-public-assets'; SHARD = int(os.environ['SHARD']); SHARDS = int(os.environ['SHARDS']); LIMIT = int(os.environ.get('LIMIT', '0')); BATCH = 40
a = HfApi(token=os.environ.get('HF_TOKEN'))
def retry(fn, *args, **kw):
    for t in range(12):
        try: return fn(*args, **kw)
        except Exception as e: time.sleep(min(300, 10 * 2 ** t) + random.random() * 10); err = e
    raise SystemExit('gave up: %s' % err)
MODE = os.environ.get('MODE', 's2orc'); PFX = 'reports/sbu_licence/' if MODE == 'sbu' else 'reports/s2orc_licence/'
dois = set(); licensed = set()
if MODE == 'sbu':
    for l in gzip.open(retry(hf_hub_download, R, PFX + 'dois.txt.gz', repo_type='dataset'), 'rt'):
        if l.strip(): dois.add(l.strip())
for i in range(20 if MODE != 'sbu' else 0):
    for l in gzip.open(os.environ.get('DOI_LOCAL') or retry(hf_hub_download, R, 'reports/s2orc_licence/none_dois_shard%02d.txt.gz' % i, repo_type='dataset'), 'rt'): dois.add(l.strip())
    if os.environ.get('DOI_LOCAL'): break
for i in range(20 if MODE != 'sbu' else 0):
    for l in gzip.open(os.environ.get('OA_LOCAL') or retry(hf_hub_download, R, 'reports/s2orc_licence/oa_shard%02d.jsonl.gz' % i, repo_type='dataset'), 'rt'):
        if not l.strip(): continue
        r = json.loads(l)
        if r.get('licence'): licensed.add(r['doi'])
    if os.environ.get('OA_LOCAL'): break
todo = sorted(dois - licensed); mine = [d for i, d in enumerate(todo) if i % SHARDS == SHARD]
if LIMIT: mine = mine[:LIMIT]
print('DOIs without a licence in OpenAlex', len(todo), 'this shard', len(mine), flush=True)
def klass(lics):
    for l in lics:
        if l['version'] not in ('vor', 'unspecified'): continue
        m = re.search(r'creativecommons\.org/licenses/(by(?:-nc)?(?:-nd|-sa)?)/', l['url'].lower()) or re.search(r'creativecommons\.org/publicdomain/zero', l['url'].lower())
        if m: return 'commercial' if (not m.groups() or m.group(1) in ('by', 'by-sa', 'by-nd')) and 'nc' not in l['url'].lower().split('licenses/')[-1][:8] else 'noncommercial'
    return 'other' if lics else 'none'
UA = {'User-Agent': 'moby-open-access-check (checks the Creative Commons licence Crossref lists for public papers)'}
out = '/tmp/crossref.jsonl.gz'; n = 0; t0 = time.time(); iss = {}
with gzip.open(out, 'wt') as o:
    for i in range(0, len(mine), BATCH):
        b = mine[i:i + BATCH]; url = 'https://api.crossref.org/works?rows=%d&select=DOI,license,ISSN&filter=%s' % (len(b), ','.join('doi:' + urllib.parse.quote(d, safe='') for d in b)); got = {}
        for t in range(10):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r: items = json.load(r)['message']['items']
                got = {x['DOI'].lower(): x.get('license') or [] for x in items}; iss.update({x['DOI'].lower(): x.get('ISSN') or [] for x in items}); break
            except urllib.error.HTTPError as e:
                w = float(e.headers.get('Retry-After') or 0) or min(300, 5 * 2 ** t); time.sleep(min(300, w) + random.random())
            except Exception: time.sleep(min(120, 5 * 2 ** t))
        for d in b:
            lic = [dict(url=x.get('URL', ''), version=x.get('content-version', ''), delay=x.get('delay-in-days')) for x in got.get(d, [])]
            o.write(json.dumps(dict(doi=d, in_crossref=d in got, licences=lic, issn=iss.get(d, []), **{'class': klass(lic)})) + '\n'); n += 1
        time.sleep(0.4)
        if (i // BATCH) % 25 == 0: print(n, 'of', len(mine), '%.0fs' % (time.time() - t0), flush=True)
if not os.environ.get('DOI_LOCAL'): retry(a.upload_file, path_or_fileobj=out, path_in_repo=PFX + os.environ.get('OUT_NAME', 'crossref_shard') + '%02d.jsonl.gz' % SHARD, repo_id=R, repo_type='dataset', commit_message='S2ORC Crossref licence check shard %d' % SHARD)
print('DONE', n, flush=True)
