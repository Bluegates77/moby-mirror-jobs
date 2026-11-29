"""Probe: what does fatcat answer for a few DOIs from GitHub's machines?"""
import json, urllib.request, urllib.error
for doi in ['10.1111/liv.15046', '10.3322/caac.20095', '10.1002/ijc.34819', '10.1371/journal.pone.0000001', '10.1016/j.neuint.2015.01.001', '10.1155/2017/8917258', '10.1186/s41118-020-00085-4']:
    u = 'https://api.fatcat.wiki/v0/release/lookup?doi=%s&expand=files&hide=abstracts,refs' % doi
    try:
        with urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'moby-open-access-copy (public Creative Commons papers)'}), timeout=60) as r:
            d = json.load(r); fs = d.get('files') or []
            print(doi, r.status, 'files', len(fs), [(f.get('mimetype'), [x['url'][:70] for x in (f.get('urls') or [])[:3]]) for f in fs[:2]], flush=True)
    except urllib.error.HTTPError as e: print(doi, 'HTTP', e.code, e.read()[:120], flush=True)
    except Exception as e: print(doi, 'ERR', type(e).__name__, str(e)[:100], flush=True)
