#!/usr/bin/env python3
"""Builds institutions.csv (name, domain, type, aliases, reserves, source) from PUBLIC open datasets, for the study site's reserved-names table.
Sources (each licence read from the publisher's own page, 2026-12-13):
  ror      ROR data dump on Zenodo, CC0 (hospitals, health bodies, companies, governments, research societies; countries are taken from its locations)
  nlm      NLM journal list J_Medline.txt, a US-government work (free to use, acknowledge NLM)
  doaj     DOAJ journal metadata, CC0 waiver
  wikidata large companies (500+ employees at least 5000), Wikidata is CC0
  seed     data/institutions_seed.csv, written by hand (public facts: names of exam bodies, agencies, big companies)
Nothing private is read. Output goes to the folder given as argument 1 (default ./out).  Network: only the public hosts above."""
import csv, io, json, os, re, sys, urllib.parse, urllib.request, zipfile
from urllib.parse import urlparse

OUT = sys.argv[1] if len(sys.argv) > 1 else 'out'
HERE = os.path.dirname(os.path.abspath(__file__))
UA = {'User-Agent': 'moby-mirror-jobs/1.0 (public data job; github.com/Bluegates77/moby-mirror-jobs)'}
os.makedirs(OUT, exist_ok=True)
TYPES = {'academic', 'hospital', 'healthcare', 'corporation', 'government', 'journal', 'science'}
GENERIC = set('hospital clinic university college company institute foundation laboratory laboratories medicalcenter healthcentre healthcenter association society council department ministry government school academy limited incorporated'.split())
DOM_RE = re.compile(r'^[a-z0-9][a-z0-9.-]*[a-z0-9]$')

def get(url, timeout=300, **kw):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()

def key(s):  # letters and digits only, lower case: the same idea as the database's _inst_key
    return re.sub(r'[^a-z0-9]', '', (s or '').lower())

def letters(s):
    return re.sub(r'[^a-z]', '', (s or '').lower())

def host(u):
    try:
        h = urlparse(u if '//' in u else '//' + u).hostname or ''
    except Exception:
        return None
    h = h.lower().removeprefix('www.')
    return h if '.' in h and len(h) <= 80 and DOM_RE.match(h) else None

def reserves_ok(name, need):
    k = letters(name)
    return len(k) >= need and k not in GENERIC

rows = {}   # (lower name, type) -> row
def add(name, typ, domain=None, aliases=(), source='', need=7, force=None):
    name = re.sub(r'\s+', ' ', (name or '')).strip()
    if not (2 <= len(name) <= 160) or typ not in TYPES:
        return
    k = (name.lower(), typ)
    al = []
    for a in aliases:
        a = re.sub(r'\s+', ' ', a or '').strip()
        if a and a.lower() != name.lower() and a not in al and 2 <= len(a) <= 60 and re.fullmatch(r'[\x20-\x7e]+', a):
            al.append(a)
    al = al[:20]
    while len('|'.join(al)) > 560:
        al.pop()
    if not re.fullmatch(r'[\x20-\x7e -￿]+', name):
        return
    r = rows.get(k)
    if r is None:
        rows[k] = dict(name=name, domain=domain or '', type=typ, aliases=al,
                       reserves=force if force is not None else reserves_ok(name, need), source=source)
    else:
        if domain and not r['domain']:
            r['domain'] = domain
        for a in al:
            if a not in r['aliases'] and len(r['aliases']) < 20 and len('|'.join(r['aliases'] + [a])) <= 560:
                r['aliases'].append(a)

# ---------- seed (hand-written, always wins on reserves) ----------
with open(os.path.join(HERE, '..', '..', 'data', 'institutions_seed.csv'), newline='', encoding='utf-8') as f:
    for r in csv.DictReader(f):
        add(r['name'], r['type'], host(r['domain']) if r['domain'] else None, [a for a in r['aliases'].split('|') if a], 'seed', force=True)
print('seed', len(rows), flush=True)

# ---------- ROR ----------
rec = json.loads(get('https://zenodo.org/api/records?q=conceptdoi:%2210.5281/zenodo.6347574%22&size=1&sort=mostrecent'))['hits']['hits'][0]
assert rec['metadata']['license']['id'] == 'cc-zero', rec['metadata']['license']   # stop if the licence ever changes
fn = [f for f in rec['files'] if f['key'].endswith('.zip')][0]
z = zipfile.ZipFile(io.BytesIO(get(fn['links']['self'])))
jn = [n for n in z.namelist() if n.endswith('.json')][0]
ror = json.loads(z.read(jn))
print('ror', fn['key'], len(ror), flush=True)
HOSP = re.compile(r'hospital|medical cent|clinic|infirmary|sanatorium|hospice', re.I)
SCI = re.compile(r'society|association|academy|council|board|foundation|institute|federation|organi[sz]ation|collaborat|alliance|network|consortium|college of', re.I)
countries = {}
for o in ror:
    for loc in o.get('locations', []):
        d = loc.get('geonames_details', {})
        if d.get('country_name'):
            countries[d['country_code']] = d['country_name']
CN = set(countries.values())
def strip_country(n):
    m = re.match(r'^(.*?)\s*\(([^()]*)\)$', n)
    return m.group(1).strip() if m and m.group(2) in CN and m.group(1).strip() else n
for o in ror:
    if o.get('status') != 'active':
        continue
    names = o.get('names', [])
    disp = next((n['value'] for n in names if 'ror_display' in n['types']), None) or (names[0]['value'] if names else None)
    t = set(o.get('types', []))
    if not disp:
        continue
    typ = None
    if 'healthcare' in t:
        typ = 'hospital' if HOSP.search(disp) else 'healthcare'
    elif 'government' in t:
        typ = 'government'
    elif 'company' in t:
        typ = 'corporation'
    elif t & {'nonprofit', 'funder', 'archive'} and SCI.search(disp):
        typ = 'science'
    for loc in o.get('locations', []):
        d = loc.get('geonames_details', {})
        if d.get('country_code') and d.get('country_name'):
            countries[d['country_code']] = d['country_name']
    if not typ:
        continue
    dom = None
    for d in o.get('domains') or []:
        dom = host(d)
        if dom: break
    if not dom:
        for l in o.get('links', []):
            if l['type'] == 'website':
                dom = host(l['value'])
                if dom: break
    al = [n['value'] for n in names if n['value'] != disp and ('alias' in n['types'] or ('label' in n['types'] and n.get('lang') in (None, 'en'))) and len(letters(n['value'])) >= 6]
    al += [n['value'] for n in names if 'acronym' in n['types'] and typ in ('government', 'healthcare', 'hospital', 'science') and len(letters(n['value'])) >= 4]
    add(strip_country(disp), typ, dom, al, 'ror')
extra = {'US': ['usa', 'unitedstates', 'america'], 'GB': ['uk', 'britain', 'greatbritain'], 'AE': ['uae'], 'CD': ['drc'], 'NG': ['ng']}
for cc, cn in countries.items():
    add(cn, 'government', None, [cc.lower()] + extra.get(cc, []), 'ror-country', need=4)
print('after ror', len(rows), flush=True)

# ---------- NLM ----------
nlm = get('https://ftp.ncbi.nlm.nih.gov/pubmed/J_Medline.txt').decode('utf-8', 'replace')
n0 = len(rows)
for blk in nlm.split('--------------------------------------------------------'):
    d = dict(re.findall(r'^(\w[\w ()]*): (.*)$', blk, re.M))
    t = d.get('JournalTitle', '').strip()
    if t:
        ab = [d.get(k, '').strip() for k in ('MedAbbr', 'IsoAbbr')]
        add(t, 'journal', None, [a for a in ab if len(letters(a)) >= 6], 'nlm', need=6)
print('nlm added', len(rows) - n0, flush=True)

# ---------- DOAJ ----------
csv.field_size_limit(10**7)
n0 = len(rows)
for r in csv.DictReader(io.StringIO(get('https://doaj.org/csv').decode('utf-8', 'replace'))):
    add(r.get('Journal title'), 'journal', host(r.get('Journal URL') or ''), [r.get('Alternative title') or ''], 'doaj', need=6)
print('doaj added', len(rows) - n0, flush=True)

# ---------- Wikidata: big companies ----------
q = '''SELECT ?c ?cLabel (MAX(?e) AS ?emp) (SAMPLE(?w) AS ?site) WHERE {
  ?c wdt:P31/wdt:P279* wd:Q4830453 ; wdt:P1128 ?e ; wdt:P856 ?w . FILTER(?e >= 5000)
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". } } GROUP BY ?c ?cLabel LIMIT 20000'''
try:
    j = json.loads(get('https://query.wikidata.org/sparql?format=json&query=' + urllib.parse.quote(q), timeout=120))
    n0 = len(rows)
    for b in j['results']['bindings']:
        nm = b['cLabel']['value']
        if not re.match(r'^Q\d+$', nm):
            add(nm, 'corporation', host(b['site']['value']), [], 'wikidata')
    print('wikidata added', len(rows) - n0, flush=True)
except Exception as e:   # a slow public endpoint must not stop the other sources
    print('wikidata skipped:', repr(e)[:200], flush=True)

# ---------- write ----------
path = os.path.join(OUT, 'institutions.csv')
src_count = {}
seen_dom = set()
with open(path, 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['name', 'domain', 'type', 'aliases', 'reserves', 'source'])
    for r in sorted(rows.values(), key=lambda r: (r['type'], r['source'] != 'seed', r['name'].lower())):
        if r['domain']:
            if (r['domain'], r['type']) in seen_dom:
                r['domain'] = ''
            else:
                seen_dom.add((r['domain'], r['type']))
        w.writerow([r['name'], r['domain'], r['type'], '|'.join(r['aliases']), 't' if r['reserves'] else 'f', r['source']])
        src_count[(r['type'], r['source'])] = src_count.get((r['type'], r['source']), 0) + 1
print('wrote', len(rows), 'rows to', path)
for k, v in sorted(src_count.items()):
    print(' ', k, v)
