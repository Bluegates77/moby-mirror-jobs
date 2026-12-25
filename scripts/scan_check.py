"""Fetches every scan file the live site lists, with no key at all, as a visitor's browser would, and matches size and fingerprint."""
import concurrent.futures, hashlib, json, sys, urllib.request

SITE = 'https://middle-child.pages.dev/assets/scans/'
HOST = 'https://huggingface.co/datasets/Middle-child/moby-site-files/resolve/main/scans/'
UA = {'User-Agent': 'research-fetch'}


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return r.read()


def files(kind):
    for c in json.loads(get(SITE + kind + '/catalog.json'))['cases']:
        get(SITE + kind + '/t/' + c['id'] + '.jpg')
        yield '%s%s/%s.vol.gz' % (HOST, kind, c['id']), c['vol']
        if 'lab' in c:
            yield '%s%s/%s.lab.gz' % (HOST, kind, c['id']), c['lab']
        for m in c.get('more', []):
            yield '%s%s/%s.%s.vol.gz' % (HOST, kind, c['id'], m['k']), m


def check(item):
    url, info = item
    try:
        b = get(url)
    except Exception as e:
        return url, 'not served: %r' % e
    if len(b) != info['bytes'] or hashlib.sha256(b).hexdigest() != info['sha']:
        return url, 'a different file'
    return url, ''


bad = 0
for kind in ('ct', 'mri'):
    todo = list(files(kind))
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        out = list(pool.map(check, todo))
    wrong = [(u, why) for u, why in out if why]
    bad += len(wrong)
    print(kind, len(out), 'files asked,', len(out) - len(wrong), 'served and matching,', round(sum(i['bytes'] for _, i in todo) / 1e6), 'MB')
    for u, why in wrong:
        print('  ', u.rsplit('/', 1)[1], why)
sys.exit(1 if bad else 0)
