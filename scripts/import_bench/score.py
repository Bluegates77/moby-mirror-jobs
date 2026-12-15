"""Scoring. Every function returns {metric: (numerator, denominator)}; numerators can be fractions. A metric a tool cannot give (field missing from its Out)
is returned as (0, den) AND listed in `unsup` so the report shows "cannot" instead of a bare 0.  See SELF-TESTS at the bottom (run by bench.py selftest)."""
import re
from common import norm, nospace
def _find_all(t, s):
    out, i = [], t.find(s)
    while i >= 0: out.append(i); i = t.find(s, i + 1)
    return out
def _gap(a, b):  # distance between two (start,end) spans, 0 when touching/overlapping
    return max(0, max(a[0], b[0]) - min(a[1], b[1]))
def typed(T, items):
    hit = val = 0
    for it in items:
        s = norm(it['text'])
        ok = s in T
        hit += ok
        v = it.get('val')
        val += 1 if (ok or (v and v in T)) else 0
    return {'typed': (hit, len(items)), 'value': (val, len(items))}
def pairs(T, prs, cap=120):
    """pair (label,value): correct only if the value's NEAREST label is its own, the label's NEAREST value is its own (mutual, strict, no ties) and they are within cap chars."""
    sp = []
    allt = [norm(x) for p in prs for x in p]
    prs = [(l, v) for l, v in prs if not any(norm(x) != o and norm(x) in o for x in (l, v) for o in allt)]   # a text that sits inside another cannot be located reliably: leave it out for every tool
    for l, v in prs:
        l, v = norm(l), norm(v); li, vi = T.find(l), T.find(v)
        sp.append(((li, li + len(l)) if li >= 0 else None, (vi, vi + len(v)) if vi >= 0 else None))
    hit = 0
    for k, (ls, vs) in enumerate(sp):
        if ls is None or vs is None: continue
        d = _gap(ls, vs)
        if d > cap: continue
        dl = [_gap(vs, o[0]) for j, o in enumerate(sp) if j != k and o[0]]
        dv = [_gap(ls, o[1]) for j, o in enumerate(sp) if j != k and o[1]]
        if all(x > d for x in dl) and all(x > d for x in dv): hit += 1
    return {'pair': (hit, len(prs))}
def order(T, snips):
    pos = [T.find(norm(s)) for s in snips]; n = len(snips); tot = n * (n - 1) // 2; ok = 0
    for a in range(n):
        for b in range(a + 1, n):
            if pos[a] >= 0 and pos[b] >= 0 and pos[a] < pos[b]: ok += 1
    return {'order': (ok, tot)}
def _clean_md(s): return norm(re.sub(r'[*_`]|\\(?=[\\`*_{}\[\]()#+\-.!|])', '', s))
def structure(md, heads, buls):
    r = {}
    H = [(len(m.group(1)), _clean_md(m.group(2))) for m in (re.match(r'^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$', ln) for ln in md.split('\n')) if m]
    r['head'] = (sum(1 for h in heads if ((h[0], norm(h[1])) in H if h[0] else any(t == norm(h[1]) for _, t in H))), len(heads))
    items = []
    for ln in md.split('\n'):
        m = re.match(r'^(\s*)(?:[-*+•▪●]|\d+[.)])\s+(.*)$', ln)
        if m: items.append((len(m.group(1).replace('\t', '    ')), _clean_md(m.group(2))))
    ind = {}
    for b in buls:
        t = norm(b[0]); cand = [i for i in items if i[1] == t]
        if cand: ind[b[0]] = cand[0][0]
    l0 = [ind[b[0]] for b in buls if b[1] == 0 and b[0] in ind]; l1 = [ind[b[0]] for b in buls if b[1] == 1 and b[0] in ind]
    base = min(l0) if l0 else (min(ind.values()) if ind else 0)
    r['bullet'] = (len(ind), len(buls))
    okl = sum(1 for b in buls if b[0] in ind and ((b[1] == 0 and ind[b[0]] == base) or (b[1] == 1 and ind[b[0]] > base)))
    r['bullet_lvl'] = (okl, len(buls))
    return r
def table_text(T, grids):
    ok = tot = 0
    for g in grids:
        import collections as _c
        cnt = _c.Counter(norm(c) for row in g for c in row if c and norm(c)); uniq = {c for c, n in cnt.items() if n == 1}   # a repeated cell text cannot be located: leave it out of both sides
        cells = [c for c in cnt if c in uniq and not any(c != o and c in o for o in cnt)]   # a cell inside another cell's text cannot be located: leave out
        uniq = set(cells)
        pos = {c: T.find(c) for c in cells}
        seq = sorted([c for c in cells if pos[c] >= 0], key=lambda c: pos[c]); nxt = {seq[i]: seq[i + 1] for i in range(len(seq) - 1)}
        for row in g:
            rc = [norm(c) for c in row if c and norm(c) in uniq]
            for a, b in zip(rc, rc[1:]):
                tot += 1; ok += (pos[a] >= 0 and pos[b] >= 0 and nxt.get(a) == b)
    return {'table_text': (ok, tot)}
def table_grid(tool_tables, truth_grids, spans):
    """exact cell position+text F1 per table; tool cells that sit inside a merged span (other than the origin) are ignored, not punished."""
    res = 0.0
    for g, sp in zip(truth_grids, spans):
        ignore = set()
        for (r0, c0, r1, c1) in sp:
            for r in range(r0, r1 + 1):
                for c in range(c0, c1 + 1):
                    if (r, c) != (r0, c0): ignore.add((r, c))
        tr = {(r, c): norm(x) for r, row in enumerate(g) for c, x in enumerate(row) if x and norm(x)}
        best = 0.0
        for tg in tool_tables or []:
            tl = {(r, c): norm(x) for r, row in enumerate(tg) for c, x in enumerate(row) if x and norm(x) and (r, c) not in ignore}
            tp = sum(1 for k, v in tl.items() if tr.get(k) == v)
            if not tl or not tr: continue
            p, rc = tp / len(tl), tp / len(tr); f = 0 if p + rc == 0 else 2 * p * rc / (p + rc); best = max(best, f)
        res += best
    return {'table_grid': (res, len(truth_grids))}
def images(found, truth):
    n = len(truth); m = len(found)
    cnt = max(0.0, 1 - abs(n - m) / n)
    left = list(map(tuple, found)); d = 0
    for t in truth:
        t = tuple(t)
        if t in left: left.remove(t); d += 1
    return {'image': (cnt, 1), 'image_dim': (d / n, 1)}
def links(found, truth):
    fu = {norm(u) for _, u in found}; fp = {(norm(a), norm(u)) for a, u in found if a}
    return {'link_url': (sum(1 for a, u in truth if norm(u) in fu), len(truth)), 'link_pair': (sum(1 for a, u in truth if (norm(a), norm(u)) in fp), len(truth))}
def chart(T, strs): return {'chart_text': (sum(1 for s in strs if norm(s) in T), len(strs))}
def fuzzy(T, full):
    from rapidfuzz import fuzz
    return {'fuzzy': (fuzz.ratio(T, norm(full)) / 100.0, 1)}
CAP = {  # metric -> Out field the tool must provide, or None when plain text is enough
    'typed': None, 'value': None, 'pair': None, 'order': None, 'chart_text': None, 'fuzzy': None,
    'head': 'md', 'bullet': 'md', 'bullet_lvl': 'md', 'table_text': None, 'table_grid': 'tables', 'image': 'images', 'image_dim': 'images',
    'link_url': 'links', 'link_pair': 'links'}
def score_doc(out, truth):
    """out: dict from a tool (never None). truth: the document's truth dict. Returns ({metric:(num,den)}, set_of_unsupported_metrics)."""
    T = norm(out.get('text', '')); r = {}
    if truth.get('typed'): r.update(typed(T, truth['typed']))
    if truth.get('pairs'): r.update(pairs(T, truth['pairs']))
    if len(truth.get('order', [])) > 1: r.update(order(T, truth['order']))
    if truth.get('tables'): r.update(table_text(T, truth['tables']))
    if truth.get('chart'): r.update(chart(T, truth['chart']))
    if truth.get('full') and truth.get('fuzzy'): r.update(fuzzy(T, ' '.join(truth['full'])))
    if truth.get('forbid'): r['noise_free'] = (sum(1 for s in truth['forbid'] if norm(s) not in T), len(truth['forbid']))
    uns = set()
    md = out.get('md')
    if truth.get('heads') or truth.get('buls'):
        if md is None:
            r['head'] = (0, len(truth.get('heads', []))); r['bullet'] = (0, len(truth.get('buls', []))); r['bullet_lvl'] = r['bullet']; uns |= {'head', 'bullet', 'bullet_lvl'}
        else: r.update(structure(md, truth.get('heads', []), truth.get('buls', [])))
    if truth.get('tables'):
        if out.get('tables') is None: r['table_grid'] = (0, len(truth['tables'])); uns.add('table_grid')
        else: r.update(table_grid(out['tables'], truth['tables'], truth.get('spans', [[]] * len(truth['tables']))))
    if truth.get('images'):
        if out.get('images') is None: r['image'] = (0, 1); r['image_dim'] = (0, 1); uns |= {'image', 'image_dim'}
        else: r.update(images(out['images'], truth['images']))
    if truth.get('links'):
        if out.get('links') is None: r['link_url'] = (0, len(truth['links'])); r['link_pair'] = r['link_url']; uns |= {'link_url', 'link_pair'}
        else: r.update(links(out['links'], truth['links']))
    return r, {m for m in uns if m in r and r[m][1] > 0}
