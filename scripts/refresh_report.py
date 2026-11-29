"""Six-monthly refresh REPORT (reads only, copies nothing). Looks at every source we keep a copy of, compares a small version marker with the last report, and writes reports/refresh/<date>.json and reports/refresh/latest.json to our Hugging Face repo. The owner decides what to copy after reading the changes. Env: HF_TOKEN."""
import os, json, re, urllib.request, datetime, time
from huggingface_hub import HfApi, hf_hub_download
R = 'Middle-child/moby-public-assets'; a = HfApi(); UA = {'User-Agent': 'moby-refresh-report (public sources, version check)'}
def get(u, t=40):
    try:
        with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=t) as r: return r.read()
    except Exception as e: return None
def head(u):
    try:
        with urllib.request.urlopen(urllib.request.Request(u, headers=UA, method='HEAD'), timeout=40) as r: return dict(last_modified=r.headers.get('Last-Modified'), size=r.headers.get('Content-Length'))
    except Exception as e: return None
now = {}
b = get('https://api.openalex.org/works?per-page=1')
if b: now['openalex_works'] = json.loads(b)['meta']['count']
b = get('https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=OPEN_ACCESS:y%20AND%20LICENSE:cc&resultType=lite&pageSize=1&format=json')
if b: now['europepmc_open_cc_fulltext'] = json.loads(b).get('hitCount')
b = get('https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=SRC:PPR&resultType=lite&pageSize=1&format=json')
if b: now['europepmc_preprints'] = json.loads(b).get('hitCount')
b = get('https://data.mendeley.com/public-api/datasets/zm33cdndxs/files?folder_id=root&version=3')
if b: now['elsevier_oa_ccby_files'] = [(x['filename'], x['size']) for x in json.loads(b)]
for y in (2027, 2026): 
    h = head('https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/desc%d.xml' % y)
    if h and int(h.get('size') or 0) > 1000000: now['mesh_latest_year'] = y; now['mesh_latest'] = h; break
b = get('https://api.github.com/repos/obophenotype/human-phenotype-ontology/releases/latest')
if b: now['hpo_release'] = json.loads(b).get('tag_name')
h = head('https://download.nlm.nih.gov/rxnorm/RxNorm_full_prescribe_current.zip')
if h: now['rxnorm_prescribe'] = h
for ds in ('jedibear/s2orc_full', 'SBU-BBL/Elsevier-OpenAccess', 'allenai/peS2o'):
    try: i = a.dataset_info(ds); now['hf:' + ds] = dict(last_modified=str(i.last_modified), sha=i.sha[:12])
    except Exception: pass
for u, k in (('https://core.ac.uk/documentation/dataset', 'core_dataset_page'), ('https://scholar.archive.org', 'ia_scholar_home')):
    b = get(u)
    if b: now[k] = dict(latest_dataset=re.findall(rb'Dataset 20\d\d-\d\d-\d\d', b)[:1], bytes=len(b))
try: prev = json.load(open(hf_hub_download(R, 'reports/refresh/latest.json', repo_type='dataset', force_download=True)))
except Exception: prev = {}
changes = {k: dict(before=prev.get(k), now=v) for k, v in now.items() if prev.get(k) != v}
rep = dict(date=str(datetime.date.today()), values=now, changed=changes, note='Report only: nothing is copied. Compare with RESEARCH.md ("Refresh every six months") and decide what to copy.')
d = '/tmp/refresh'; os.makedirs(d, exist_ok=True)
for n in (rep['date'], 'latest'):
    json.dump(now if n == 'latest' else rep, open('%s/%s.json' % (d, n), 'w'), indent=1, default=str)
a.upload_folder(repo_id=R, repo_type='dataset', folder_path=d, path_in_repo='reports/refresh', commit_message='Refresh report %s' % rep['date'])
print(json.dumps(changes, indent=1, default=str)[:3000])
