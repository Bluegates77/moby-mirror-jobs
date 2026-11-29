"""Sizes and licence fields of OpenAIRE Graph dump (Zenodo), HAL, SciELO ArticleMeta, DOAJ and Paperity, asked from GitHub's machines."""
import json, re, urllib.request, urllib.parse
UA = {'User-Agent': 'moby-open-access-check (public open-access services)'}
def get(u, n=600000, t=40):
    with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=t) as r: return r.status, r.read(n)
def head(u):
    try:
        with urllib.request.urlopen(urllib.request.Request(u, headers=UA, method='HEAD'), timeout=40) as r: return r.status, r.headers.get('Content-Length')
    except Exception as e: return 'ERR', str(e)[:60]
def run(name, fn):
    try: print(name, fn(), flush=True)
    except Exception as e: print(name, 'ERR', type(e).__name__, str(e)[:100], flush=True)
def zen():
    out = []
    for q in ('conceptdoi:"10.5281/zenodo.3516917"', 'title:"OpenAIRE Graph" AND resource_type.type:dataset'):
        try:
            s, b = get('https://zenodo.org/api/records?q=' + urllib.parse.quote(q) + '&size=5&sort=mostrecent&all_versions=false')
            for h in json.loads(b)['hits']['hits']: out.append((h['metadata']['title'][:70], h['metadata'].get('publication_date'), (h['metadata'].get('license') or {}).get('id'), round(sum(f['size'] for f in h.get('files', [])) / 1e9, 1), 'GB', [f['key'][:40] for f in h.get('files', [])][:8]))
        except Exception as e: out.append(('ERR', q[:30], str(e)[:60]))
    return out
def hal():
    r = {}
    for k, q in (('all', 'q=*:*'), ('with_file', 'q=*:*&fq=submitType_s:file'), ('med', 'q=*:*&fq=submitType_s:file&fq=domain_s:1.sdv*')):
        s, b = get('https://api.archives-ouvertes.fr/search/?' + q + '&rows=0&wt=json'); r[k] = json.loads(b)['response']['numFound']
    s, b = get('https://api.archives-ouvertes.fr/search/?q=*:*&fq=submitType_s:file&rows=0&wt=json&facet=true&facet.field=licence_s&facet.limit=6'); r['licences'] = json.loads(b)['facet_counts']['facet_fields']['licence_s'][:12]
    return r
def scielo():
    r = []
    for u in ('https://articlemeta.scielo.org/api/v1/collection/', 'http://articlemeta.scielo.org/api/v1/collection/', 'https://articlemeta.scielo.org/api/v1/article/counts/?collection=scl', 'https://search.scielo.org/?q=*&count=1&output=json'):
        try: s, b = get(u, 4000); r.append((u[-60:], s, b[:160]))
        except Exception as e: r.append((u[-60:], 'ERR', str(e)[:60]))
    return r
def doaj():
    s, b = get('https://doaj.org/api/search/articles/%2A?pageSize=1'); t = json.loads(b)['total']
    s2, h = get('https://doaj.org/docs/public-data-dump/', 300000); links = re.findall(rb'href="([^"]+\.(?:gz|zip|tar)[^"]*)"', h)[:6]
    return t, [(l.decode()[:90], head(l.decode())) for l in links]
def pap():
    return head('https://paperity.org/'), get('https://paperity.org/robots.txt', 2000)[1][:200]
for n, f in (('OpenAIRE/Zenodo', zen), ('SciELO', scielo), ('DOAJ', doaj)): run(n, f)
