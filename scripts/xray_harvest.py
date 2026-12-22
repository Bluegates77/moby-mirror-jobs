"""Collects openly licensed radiographs, region by region, for the parts of the body no dataset covers.

Env: SRC = openi (PubMed Central figures through NLM Open-i) or commons (Wikimedia Commons), HF_TOKEN, optional DRY=1, ONLY=<region,region>.
Only images that carry an explicit Creative Commons or public-domain licence are kept. Each licence class gets its own folder:
datasets/<src>-xray/<licence>/<region>/<health|disease>/<file>, with an INDEX.json per licence folder giving source page, author, licence and caption.
Labels come from search words and captions, so nothing here is confirmed: a person must look at each image before it is shown."""
import io, json, os, re, shutil, sys, time, urllib.error, urllib.parse, urllib.request, collections
from huggingface_hub import HfApi

REPO = 'Middle-child/moby-public-assets'
UA = {'User-Agent': 'open-image-mirror/1.0 (batch job, low rate)', 'Accept': '*/*'}
PER = 30  # most kept per region and state, per source

# region: (words one of which the caption or title must hold, health searches, disease searches)
R = {
 'skull': ('skull cranial calvari cranium', 'skull', 'skull fracture|skull lytic lesions myeloma|Paget disease skull'),
 'sella': ('sella pituitary', 'sella turcica lateral skull', 'enlarged sella turcica'),
 'facial-bones-orbits': ('facial orbit zygoma maxilla', 'facial bones|orbit', 'orbital fracture radiograph|zygomatic fracture|maxillofacial fracture'),
 'nasal-bone': ('nasal', 'nasal bone lateral', 'nasal bone fracture'),
 'paranasal-sinuses': ('sinus sinuses waters caldwell', 'paranasal sinuses Waters view', 'sinusitis Waters view|maxillary sinus opacification'),
 'mandible-tmj': ('mandib temporomandibular jaw', 'mandible|temporomandibular joint', 'mandible fracture|jaw cyst panoramic|ameloblastoma radiograph'),
 'salivary-glands': ('sialogra salivary parotid submandibular', 'sialogram', 'sialolithiasis radiograph|sialogram Sjogren'),
 'ear-mastoid': ('mastoid temporal cochlear', 'mastoid Schuller view', 'mastoiditis radiograph'),
 'neck-airway': ('neck airway epiglott adenoid retropharyn larynx trachea', 'lateral neck soft tissue', 'epiglottitis neck radiograph|croup steeple sign|adenoid hypertrophy radiograph|retropharyngeal abscess radiograph'),
 'cervical-spine': ('cervical atlas odontoid', 'cervical spine', 'cervical spine fracture radiograph|cervical spondylosis radiograph|atlantoaxial subluxation'),
 'thoracic-spine': ('thoracic vertebra dorsal', 'thoracic spine', 'thoracic vertebral fracture radiograph|ankylosing spondylitis spine radiograph|kyphosis radiograph'),
 'ribs': ('rib', 'ribs oblique', 'rib fracture radiograph|cervical rib|rib notching'),
 'sternum': ('stern', 'sternum lateral', 'sternum fracture radiograph|pectus excavatum radiograph'),
 'clavicle-ac': ('clavicle clavicular acromioclavicular', 'clavicle', 'clavicle fracture radiograph|acromioclavicular dislocation'),
 'scapula': ('scapula', 'scapula', 'scapula fracture radiograph|winged scapula radiograph'),
 'tuberculosis-chest': ('tubercul', '', 'pulmonary tuberculosis chest radiograph|miliary tuberculosis chest'),
 'neonatal-chest-abdomen': ('neonat newborn preterm infant', 'neonatal chest radiograph', 'respiratory distress syndrome neonate|necrotizing enterocolitis pneumatosis radiograph|congenital diaphragmatic hernia radiograph'),
 'lines-tubes-implants': ('tube catheter line pacemaker implant prosthe wire', 'central venous catheter chest radiograph position', 'malpositioned nasogastric tube radiograph|pacemaker lead fracture radiograph|prosthesis loosening radiograph'),
 'foreign-body': ('foreign swallow ingest coin battery', '', 'foreign body ingestion radiograph|button battery radiograph|aspirated foreign body chest'),
 'oesophagus': ('esophag oesophag barium swallow', 'barium swallow', 'achalasia barium|esophageal carcinoma barium swallow|Zenker diverticulum barium|hiatal hernia barium'),
 'stomach-duodenum': ('stomach gastric duoden barium upper', 'upper gastrointestinal series barium', 'gastric cancer barium|duodenal atresia double bubble|pyloric stenosis radiograph'),
 'small-bowel': ('bowel ileus ileal jejun small', 'small bowel follow through', 'small bowel obstruction radiograph|Crohn disease small bowel barium string sign'),
 'colon-rectum': ('colon enema rectum sigmoid caec cec', 'barium enema', 'sigmoid volvulus radiograph|colon carcinoma barium enema apple core|ulcerative colitis barium enema|Hirschsprung contrast enema|intussusception contrast enema|toxic megacolon radiograph'),
 'abdomen-plain': ('abdom bowel gas peritone', 'abdominal radiograph bowel gas', 'pneumoperitoneum radiograph|free gas under diaphragm|ascites abdominal radiograph'),
 'liver-biliary': ('biliary bile cholang gallbladder gallstone liver hepat', 'cholangiogram', 'gallstones abdominal radiograph|choledocholithiasis ERCP|primary sclerosing cholangitis cholangiogram|porcelain gallbladder'),
 'pancreas-spleen': ('pancrea spleen splen', 'pancreatogram ERCP', 'chronic pancreatitis calcification radiograph|splenic calcification radiograph'),
 'urinary-contrast': ('urogra pyelogra cystogra urethrogra bladder ureter kidney renal', 'intravenous urogram|cystogram', 'hydronephrosis urogram|vesicoureteral reflux voiding cystourethrogram|urethral stricture urethrogram|bladder rupture cystogram'),
 'kub-normal': ('kidney ureter bladder kub', 'KUB radiograph', 'staghorn calculus radiograph|bladder stone radiograph'),
 'uterus-tubes': ('hysterosalping uter fallopian tub', 'hysterosalpingogram', 'tubal occlusion hysterosalpingography|bicornuate uterus hysterosalpingogram|hydrosalpinx hysterosalpingogram'),
 'male-reproductive': ('penile scrot testi vas seminal', '', 'penile fracture cavernosography|scrotal calcification radiograph|vasography'),
 'sacrum-coccyx': ('sacr coccy', 'sacrum coccyx', 'coccyx fracture radiograph|sacral tumor radiograph'),
 'sacroiliac-joints': ('sacroili', 'sacroiliac joints', 'sacroiliitis radiograph'),
 'shoulder': ('shoulder glenohumeral humer', 'shoulder', 'shoulder dislocation radiograph|rotator cuff calcific tendinitis radiograph'),
 'elbow-forearm': ('elbow forearm radius ulna', 'elbow|forearm', 'elbow dislocation radiograph adult|Monteggia fracture|Galeazzi fracture'),
 'wrist': ('wrist carpal scaphoid lunate', 'wrist', 'scaphoid fracture radiograph|perilunate dislocation|Colles fracture|Kienbock disease radiograph'),
 'hand-fingers': ('hand finger phalan metacarp thumb', 'hand', 'rheumatoid arthritis hand radiograph|gout hand radiograph|enchondroma hand radiograph|psoriatic arthritis pencil in cup'),
 'bone-age-metabolic': ('rickets bone age hyperparathyroid osteopetrosis scurvy metaphys', 'bone age hand radiograph', 'rickets radiograph|hyperparathyroidism subperiosteal resorption|osteogenesis imperfecta radiograph|achondroplasia radiograph'),
 'hip-pelvis': ('hip pelvi femoral acetab', 'pelvis anteroposterior', 'hip fracture radiograph|avascular necrosis femoral head radiograph|slipped capital femoral epiphysis|Perthes disease radiograph'),
 'femur': ('femur femoral', 'femur', 'femoral shaft fracture radiograph|osteomyelitis femur radiograph'),
 'knee-patella': ('knee patell', 'knee lateral|patella skyline view', 'patella fracture radiograph|chondrocalcinosis knee|Osgood Schlatter radiograph'),
 'tibia-fibula': ('tibia fibula leg', 'tibia fibula', 'tibia fracture radiograph|osteomyelitis tibia radiograph'),
 'ankle': ('ankle malleol talus', 'ankle mortise view', 'ankle fracture radiograph'),
 'foot-toes-heel': ('foot feet toe calcane metatars heel', 'foot|calcaneus axial view', 'calcaneal fracture radiograph|Lisfranc injury radiograph|hallux valgus radiograph|diabetic foot osteomyelitis radiograph|flatfoot radiograph'),
 'aorta-arteries': ('angiogra arter aort aneurysm', 'angiogram normal artery', 'aortic aneurysm aortogram|renal artery stenosis angiogram|pulmonary angiogram embolism|peripheral arterial occlusion angiogram'),
 'veins': ('venogra phlebogra vein venous', 'venogram', 'deep vein thrombosis venography|superior vena cava obstruction venogram'),
 'spinal-canal': ('myelogra', 'myelogram', 'myelography spinal stenosis'),
 'joints-arthrography': ('arthrogra', 'arthrogram', 'arthrography tear radiograph'),
 'lymphatics-fistulas': ('lymphangiogra lymphogra fistulogra sinogram dacryocystogra ductogra galactogra', 'lymphangiogram|dacryocystogram', 'fistulogram|lymphangiography chylous leak|galactogram intraductal papilloma'),
}
NOT_XRAY = re.compile(r'\b(CT|computed tomograph|MRI|magnetic resonance|ultraso|sonogra|echocardio|endoscop|histolog|photomicro|immunohisto|scintigra|PET[- /]|intraoperative photo|clinical photo|veterinar|canine|feline|equine|\bdog\b|\bcat\b|\brat\b|\bmouse\b)', re.I)
XRAY = re.compile(r'radiogra|x[- ]?ray|roentgen|film|barium|enema|angiogra|urogra|pyelogra|cystogra|urethrogra|cholang|ERCP|hysterosalping|myelogra|arthrogra|venogra|sialogra|mammogra|orthopantom|panoramic|lymphangio|fistulogra|view', re.I)


def fetch(url, binary=False, tries=6):
    for i in range(tries):
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90).read()
            return data if binary else json.loads(data)
        except Exception as e:
            err = e; wait = 8 * (i + 1)
            if getattr(e, 'code', None) == 429:  # the site asks us to slow down: wait as long as it says
                after = str(e.headers.get('Retry-After') or '')
                wait = min(int(after), 300) if after.isdigit() else 60 * (i + 1)
            time.sleep(wait)
    print('  gave up', url[:120], err, flush=True)
    return None


def licence_folder(s):
    s = (s or '').lower().replace('_', '-').replace(' ', '-')
    if 'publicdomain' in s or 'public-domain' in s or 'cc0' in s or s.startswith('pd'):
        return 'cc0-pd'
    m = re.search(r'(by(?:-nc)?(?:-nd|-sa)?)(?=[-/]|$)', s.split('licenses/')[-1] if 'licenses/' in s else (s[3:] if s.startswith('cc-') else ''))
    if not m:
        return None
    return {'by': 'cc-by', 'by-sa': 'cc-by-sa', 'by-nc': 'cc-by-nc', 'by-nc-sa': 'cc-by-nc-sa', 'by-nc-nd': 'cc-by-nc-nd'}.get(m.group(1))


def clean(s):
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', s or '')).strip()


def relevant(words, text, need_xray=True):
    t = text.lower()
    return any(re.search(r'\b' + re.escape(w), t) for w in words.split()) and not NOT_XRAY.search(text) and (not need_xray or bool(XRAY.search(text)))


def openi(query, words, state):
    q = query if state == 'disease' else 'normal ' + query
    p = dict(query=q, it='x', lic='by,bync,byncnd,byncsa', m=1, n=100)
    j = fetch('https://openi.nlm.nih.gov/api/search?' + urllib.parse.urlencode(p))
    time.sleep(1.5)
    for x in (j or {}).get('list', []) or []:
        lic = licence_folder(x.get('licenseURL'))
        img = x.get('image') or {}; cap = clean(img.get('caption')); title = clean(x.get('title'))
        if not lic or not x.get('imgLarge') or not relevant(words, cap):
            continue
        if state == 'health' and not re.search(r'\bnormal\b', cap, re.I):
            continue
        yield dict(id='%s_%s' % (x.get('uid'), img.get('id', '')), url='https://openi.nlm.nih.gov' + x['imgLarge'], licence=lic, licence_url=x.get('licenseURL'),
                   page=x.get('pmc_url'), author=clean(str(x.get('authors'))), title=title, journal=x.get('journal_title'), caption=cap[:900], query=q)


def commons(query, words, state):
    q = query.replace(' radiograph', '')
    searches = ['%s X-ray' % q, '%s radiograph' % q] if state == 'disease' else ['normal %s X-ray' % q, '%s X-ray Häggström' % q]
    for s in searches:
        p = dict(action='query', format='json', generator='search', gsrnamespace=6, gsrlimit=50, gsrsearch=s + ' filetype:bitmap',
                 prop='imageinfo', iiprop='url|extmetadata|size', iiurlwidth=1920)  # one of Wikimedia's standard widths
        j = fetch('https://commons.wikimedia.org/w/api.php?' + urllib.parse.urlencode(p))
        time.sleep(2)
        for x in sorted(((j or {}).get('query', {}).get('pages', {})).values(), key=lambda v: v.get('index', 0)):
            ii = (x.get('imageinfo') or [{}])[0]; m = ii.get('extmetadata') or {}
            val = lambda k: clean(str((m.get(k) or {}).get('value', '')))
            lic = licence_folder(val('LicenseShortName')) or licence_folder(val('LicenseUrl'))
            text = '%s %s %s' % (x.get('title', ''), val('ImageDescription'), val('Categories').replace('|', ' '))
            if not lic or not ii.get('url') or not relevant(words, text) or min(ii.get('width', 0), ii.get('height', 0)) < 300:
                continue
            if state == 'health' and not re.search(r'\bnormal\b', text, re.I):
                continue
            yield dict(id=str(x['pageid']), url=ii.get('thumburl') or ii['url'], licence=lic, licence_url=val('LicenseUrl') or val('LicenseShortName'),
                       page=ii.get('descriptionurl'), author=val('Artist'), title=x.get('title'), caption=val('ImageDescription')[:900], query=s)


def held(dest):
    """Rows saved by earlier runs, so a stopped job carries on instead of starting again."""
    rows = []
    for lic in ('cc0-pd', 'cc-by', 'cc-by-sa', 'cc-by-nc', 'cc-by-nc-sa', 'cc-by-nc-nd'):
        url = 'https://huggingface.co/datasets/%s/resolve/main/%s/%s/INDEX.json' % (REPO, dest, lic)
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90).read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                continue
            raise  # never carry on blind: that would overwrite the saved index with a shorter one
        rows += [(lic, r) for r in json.loads(data)]
    return rows


def save(src, out, dest, index, counts, regions):
    for lic, rows in index.items():
        os.makedirs(os.path.join(out, lic), exist_ok=True)
        with open(os.path.join(out, lic, 'INDEX.json'), 'w') as f:
            json.dump(rows, f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, lic, 'CREDITS.txt'), 'w') as f:
            f.write('Each image keeps its own author and licence: see INDEX.json (source page, author, licence link).\nLicence class of this folder: %s. Labels come from search words and captions and have not been reviewed by a person.\n' % lic)
    with open(os.path.join(out, 'SUMMARY.json'), 'w') as f:
        json.dump({r: {s: counts[r, s] for s in ('health', 'disease')} for r in regions}, f, indent=1)
    HfApi().upload_folder(repo_id=REPO, repo_type='dataset', folder_path=out, path_in_repo=dest, commit_message='%s radiographs by region, licence folders' % src)


def main():
    src = os.environ['SRC']; search = {'openi': openi, 'commons': commons}[src]
    only = set(filter(None, os.environ.get('ONLY', '').split(',')))
    dry = os.environ.get('DRY') == '1'
    out = os.environ.get('WORK', '/tmp/harvest'); shutil.rmtree(out, ignore_errors=True)
    dest = 'datasets/%s-xray' % src
    pause = 5 if src == 'commons' else 0.7
    index = collections.defaultdict(list); counts = collections.Counter(); seen = set()
    for lic, row in held(dest):
        index[lic].append(row); counts[row['region'], row['state']] += 1; seen.add(row['url'])
    print('already held', len(seen), flush=True)
    regions = list(R)
    start = last = time.time(); unsaved = 0
    for region, (words, health, disease) in R.items():
        if only and region not in only:
            continue
        if time.time() - start > 5 * 3600:  # leave before the job limit; the next run carries on
            print('time is up before', region, flush=True); break
        for state, queries in (('health', health), ('disease', disease)):
            qs = [q for q in queries.split('|') if q]
            if not qs or counts[region, state] >= PER:
                continue
            found = [list(search(q, words, state)) for q in qs]
            # round robin over the searches, so one common condition cannot fill the whole cell
            for row in range(max(map(len, found), default=0)):
                for lst in found:
                    if row >= len(lst) or counts[region, state] >= PER:
                        continue
                    it = lst[row]
                    if it['url'] in seen:
                        continue
                    seen.add(it['url'])
                    if dry:
                        counts[region, state] += 1; continue
                    data = fetch(it['url'], binary=True, tries=3); time.sleep(pause)
                    if not data or len(data) < 4000 or not (data[:2] == b'\xff\xd8' or data[:4] in (b'\x89PNG', b'GIF8')):
                        continue
                    ext = '.jpg' if data[:2] == b'\xff\xd8' else '.png' if data[:4] == b'\x89PNG' else '.gif'
                    rel = '%s/%s/%s%s' % (region, state, re.sub(r'[^A-Za-z0-9._-]', '_', it['id'])[:90], ext)
                    path = os.path.join(out, it['licence'], rel); os.makedirs(os.path.dirname(path), exist_ok=True)
                    open(path, 'wb').write(data)
                    index[it['licence']].append(dict(it, file=rel, region=region, state=state, bytes=len(data), reviewed=False))
                    counts[region, state] += 1; unsaved += 1
                    if unsaved and time.time() - last > 600:
                        save(src, out, dest, index, counts, regions); last = time.time(); unsaved = 0
                        print('saved', sum(map(len, index.values())), flush=True)
            print('%-24s %-8s %d' % (region, state, counts[region, state]), flush=True)
    print('TOTAL', sum(counts.values()))
    if dry:
        return
    if not index:
        sys.exit('nothing collected')
    save(src, out, dest, index, counts, regions)
    mine = {f.path[len(dest) + 1:]: f.size for f in HfApi().list_repo_tree(REPO, path_in_repo=dest, repo_type='dataset', recursive=True) if hasattr(f, 'size')}
    bad = [r['file'] for lic, rows in index.items() for r in rows if mine.get(lic + '/' + r['file']) != r['bytes']]
    if bad:
        sys.exit('upload check failed: %d' % len(bad))
    print('VERIFIED', sum(map(len, index.values())), 'images at', dest)


if __name__ == '__main__':
    main()
