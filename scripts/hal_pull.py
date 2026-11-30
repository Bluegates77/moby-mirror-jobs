"""HAL (French open archive, open API, no key): CC-licensed documents with a file in science and medicine domains, minus everything we already hold (by DOI), as a paper list for pdf-papers.yml.
MODE=harvest -> reports/hal/hal_cc.jsonl.gz ; MODE=filter -> datasets/openalex-oa-gap/articles/to_fetch_hal.jsonl.gz (rows not held, row format of the main list; class_ comm or nc).
Also writes counts to reports/hal/COUNTS.json. Env: MODE, HF_TOKEN."""
import os, re, json, gzip, time, random, urllib.request, urllib.parse, urllib.error, glob, collections
from huggingface_hub import HfApi, hf_hub_download
R = 'Middle-child/moby-public-assets'; MODE = os.environ['MODE']; a = HfApi(); UA = {'User-Agent': 'moby-open-access-copy (public Creative Commons documents on HAL)'}
def retry(fn, *args, **kw):
    for t in range(10):
        try: return fn(*args, **kw)
        except Exception: time.sleep(min(300, 10 * 2 ** t) + random.random() * 10)
    raise SystemExit('gave up')
def klass(u):
    m = re.search(r'creativecommons\.org/licenses/(by(?:-nc)?(?:-nd|-sa)?)/', (u or '').lower()) or re.search(r'creativecommons\.org/publicdomain/zero', (u or '').lower())
    if not m: return '', ''
    g = m.group(1) if m.groups() else 'cc0'; return ('nc' if 'nc' in g else 'comm'), 'cc-' + g if g != 'cc0' else 'cc0'
if MODE == 'harvest':
    lic = ' OR '.join('"https://creativecommons.org/licenses/%s/%s/"' % (k, v) for k in ('by', 'by-sa', 'by-nd', 'by-nc', 'by-nc-sa', 'by-nc-nd') for v in ('4.0', '3.0', '2.0', '1.0')) + ' OR "https://creativecommons.org/publicdomain/zero/1.0/"'
    dom = ' OR '.join('0.' + d for d in ('sdv', 'chim', 'phys', 'sde', 'math', 'info', 'scco', 'stat', 'spi'))
    cur = '*'; n = 0; out = '/tmp/hal.jsonl.gz'
    with gzip.open(out, 'wt') as o:
        while True:
            q = 'https://api.archives-ouvertes.fr/search/?q=*:*&wt=json&rows=1000&sort=docid%20asc&cursorMark=' + urllib.parse.quote(cur) + '&fq=submitType_s:file&fq=' + urllib.parse.quote('licence_s:(%s)' % lic) + '&fq=' + urllib.parse.quote('domain_s:(%s)' % dom) + '&fl=halId_s,doiId_s,title_s,producedDateY_i,licence_s,fileMain_s,docType_s,domain_s,uri_s'
            d = None
            for t in range(8):
                try:
                    with urllib.request.urlopen(urllib.request.Request(q, headers=UA), timeout=90) as r: d = json.load(r); break
                except Exception: time.sleep(min(120, 5 * 2 ** t))
            if d is None: raise SystemExit('HAL did not answer')
            for x in d['response']['docs']:
                if x.get('fileMain_s'): o.write(json.dumps(x) + '\n'); n += 1
            nxt = d.get('nextCursorMark')
            if not d['response']['docs'] or nxt == cur: break
            cur = nxt; time.sleep(0.5)
            if n % 20000 < 1000: print('harvested', n, flush=True)
    print('HAL CC documents with a file', n, flush=True); retry(a.upload_file, path_or_fileobj=out, path_in_repo='reports/hal/hal_cc.jsonl.gz', repo_id=R, repo_type='dataset', commit_message='HAL CC documents with a file (science and medicine)')
else:
    held = set()
    for nm in ['meta_extra'] + ['meta_shard%02d' % i for i in range(20)]:
        for l in gzip.open(retry(hf_hub_download, R, 'reports/holdings/%s.txt.gz' % nm, repo_type='dataset'), 'rt'): held.add(l.strip())
    for i in range(20):
        for l in gzip.open(retry(hf_hub_download, R, 'reports/holdings/s2orc_shard%02d.txt.gz' % i, repo_type='dataset'), 'rt'): held.add(l.strip())
    print('held DOIs', len(held), flush=True); C = collections.Counter(); n = 0; out = '/tmp/to_fetch_hal.jsonl.gz'
    with gzip.open(out, 'wt') as o:
        for l in gzip.open(retry(hf_hub_download, R, 'reports/hal/hal_cc.jsonl.gz', repo_type='dataset'), 'rt'):
            x = json.loads(l); C['total'] += 1; doi = (x.get('doiId_s') or '').lower()
            if doi and doi in held: C['duplicate_doi'] += 1; continue
            cl, lc = klass(x.get('licence_s'))
            if not cl: C['no_class'] += 1; continue
            C['new_' + cl] += 1; n += 1
            o.write(json.dumps(dict(id='https://hal.science/' + x['halId_s'], doi=doi or None, year=x.get('producedDateY_i'), type=x.get('docType_s'), licence=lc, oa_status='green', pdf=x['fileMain_s'], landing=x.get('uri_s'), host='HAL', source_type='repository', title=(x.get('title_s') or [''])[0], first_author=None, **{'class_': cl})) + '\n')
    print('new from HAL', n, dict(C), flush=True)
    retry(a.upload_file, path_or_fileobj=out, path_in_repo='datasets/openalex-oa-gap/articles/to_fetch_hal.jsonl.gz', repo_id=R, repo_type='dataset', commit_message='paper list: HAL documents not held')
    open('/tmp/counts.json', 'w').write(json.dumps(dict(C))); retry(a.upload_file, path_or_fileobj='/tmp/counts.json', path_in_repo='reports/hal/COUNTS.json', repo_id=R, repo_type='dataset', commit_message='HAL counts')
