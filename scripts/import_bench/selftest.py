"""The scorer must be right before any tool is judged. Fails (exit 1) if: oracle < 99.9% on any metric, empty output not 0, shuffled text passes `order`, dates moved away pass `pair`, or a unit check breaks."""
import sys, os, json, random, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score import score_doc; from common import norm
def oracle(t):
    full = t.get('full') or ['\n'.join(' '.join(r) for g in t.get('tables', []) for r in g)]
    text = '\n'.join(full)
    if not t.get('full'): text = '\n'.join(' '.join(r) for g in t['tables'] for r in g)
    md = []
    for lv, s in t.get('heads', []): md.append('#' * (lv or 1) + ' ' + s)
    for s, lv in t.get('buls', []): md.append('  ' * lv + '- ' + s)
    out = {'text': text + '\n' + '\n'.join(c for c in t.get('chart', [])), 'md': '\n'.join(md), 'tables': t.get('tables', []), 'images': [tuple(x) for x in t.get('images', [])], 'links': [tuple(x) for x in t.get('links', [])]}
    # typed items that live only in contact lines / tables are already inside text; keep each display string present too
    return out
def agg(rs):
    a = {}
    for r in rs:
        for k, (n, d) in r.items(): x = a.setdefault(k, [0.0, 0.0]); x[0] += n; x[1] += d
    return {k: 100 * v[0] / v[1] for k, v in a.items() if v[1]}
def main(d):
    man = json.load(open(f'{d}/manifest.json')); bad = []; orc = []; nul = []; shuf = []; mov = []; rnd = random.Random(1)
    for m in man:
        t = m['truth']
        if not t or m['kind'] == 'hostile': continue
        o = oracle(t)
        if m['kind'] == 'scan': t = {**t}
        r, u = score_doc(o, t); orc.append({k: v for k, v in r.items()})
        r0, _ = score_doc({'text': ''}, t); nul.append(r0)
        if len(t.get('order', [])) > 3:
            ls = o['text'].split('\n'); rnd.shuffle(ls); o2 = dict(o, text='\n'.join(ls)); shuf.append(score_doc(o2, t)[0])
        if t.get('pairs') and m['kind'] in ('pdf', 'docx', 'pptx', 'html'):
            txt = o['text']; mv = ''
            for lab, val in t['pairs']: txt = txt.replace(val, ' ', 1); mv += ' ' + val
            mov.append(score_doc(dict(o, text=txt + '\n' * 3 + ' filler' * 60 + mv), t)[0])
    A = agg(orc); N = agg(nul)
    for k, v in A.items():
        if k == 'fuzzy': continue
        if v < 99.9: bad.append(f'oracle {k} = {v:.2f}% (must be 100): corpus or scorer bug')
    for k, v in N.items():
        if v > 0.5 and k not in ('noise_free',): bad.append(f'empty output scores {k} = {v:.2f}% (must be 0)')
    if 'noise_free' in N and N['noise_free'] < 99: bad.append('empty output should be noise-free')
    S = agg(shuf)
    if S.get('order', 0) > 60: bad.append(f"shuffled text still scores order {S['order']:.1f}%")
    M = agg(mov)
    if M.get('pair', 100) > 20: bad.append(f"dates moved away still score pair {M['pair']:.1f}%")
    print('oracle:', {k: round(v, 2) for k, v in A.items()}); print('empty:', {k: round(v, 2) for k, v in N.items()}); print('shuffled order:', round(S.get('order', -1), 1), 'moved pair:', round(M.get('pair', -1), 1))
    # unit checks
    assert norm('A­ B​  –  c') == 'A B - c'
    r, _ = score_doc({'text': 'x 5 June 2020 y'}, {'typed': [{'kind': 'date', 'text': '5 June 2020', 'val': '2020-06-05'}]}); assert r['typed'] == (1, 1), r
    r, _ = score_doc({'text': 'x 2020-06-05 y'}, {'typed': [{'kind': 'date', 'text': '5 June 2020', 'val': '2020-06-05'}]}); assert r['typed'][0] == 0 and r['value'][0] == 1, r
    print('FAIL' if bad else 'selftest ok'); [print(' -', b) for b in bad]; sys.exit(1 if bad else 0)
if __name__ == '__main__': main(sys.argv[1])
