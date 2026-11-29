"""Probe from GitHub's machines: (a) fatcat, (b) Wayback availability + snapshot fetch for blocked publisher PDF addresses."""
import json, urllib.request, urllib.parse, urllib.error, time
UA = {'User-Agent': 'moby-open-access-copy (public Creative Commons papers)'}
def get(u, n=None, t=25):
    with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=t) as r: return r.status, (r.read(n) if n else r.read())
for doi in ['10.1111/liv.15046', '10.1371/journal.pone.0000001']:
    try: s, b = get('https://api.fatcat.wiki/v0/release/lookup?doi=%s&expand=files&hide=abstracts,refs' % doi, t=20); d = json.loads(b); print('FATCAT', doi, s, 'files', len(d.get('files') or []), flush=True)
    except Exception as e: print('FATCAT', doi, 'ERR', type(e).__name__, str(e)[:80], flush=True)
urls = ['https://onlinelibrary.wiley.com/doi/pdfdirect/10.1111/liv.15046', 'https://onlinelibrary.wiley.com/doi/pdfdirect/10.3322/caac.20095', 'https://downloads.hindawi.com/journals/crp/2011/250970.pdf', 'https://downloads.hindawi.com/archive/2013/713959.pdf', 'https://www.mdpi.com/2673-4532/6/4/56/pdf', 'https://link.springer.com/content/pdf/10.1186/s41118-020-00085-4.pdf', 'https://www.tandfonline.com/doi/pdf/10.1080/00028487.2020.1717377', 'https://academic.oup.com/jid/article-pdf/222/1/1/33198560/jiaa001.pdf']
for u in urls:
    try:
        s, b = get('https://archive.org/wayback/available?url=' + urllib.parse.quote(u, safe=''), t=25); a = json.loads(b).get('archived_snapshots', {}).get('closest') or {}
        if not a.get('available'): print('WAYBACK none', u[:70], flush=True); continue
        ts = a['timestamp']; snap = 'https://web.archive.org/web/%sid_/%s' % (ts, u)
        s2, head = get(snap, 8, 40); print('WAYBACK', u[:60], 'snapshot', ts, 'status', a.get('status'), 'pdf' if head.startswith(b'%PDF') else 'not pdf %r' % head[:6], flush=True)
    except Exception as e: print('WAYBACK', u[:60], 'ERR', type(e).__name__, str(e)[:80], flush=True)
    time.sleep(1)
