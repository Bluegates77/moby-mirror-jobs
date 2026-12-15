"""Import bake-off, step 1: generated PDFs (truth known exactly) laid out many ways; each tool must find the typed parts and the structure.
Usage: bench.py make --n 400 --dir work | bench.py run --dir work --shard 3 --of 20 --out s3.json | bench.py merge s*.json
Tools (licence): pdfplumber MIT, pdfminer.six MIT, pypdf BSD-3, pypdfium2 Apache-2.0/BSD-3, PyMuPDF AGPL-3.0 (benchmark only: never copied into the site)."""
import sys, os, json, re, random, argparse, time, glob
MONTHS = ['January','February','March','April','May','June','July','August','September','October','November','December']
def forms(d):
    y, m, dd = d
    mn = MONTHS[m-1]
    return [(f'{y}-{m:02d}-{dd:02d}', 'iso'), (f'{mn[:3]} {dd}, {y}', 'mdy'), (f'{dd} {mn} {y}', 'dmy'), (f'{m:02d}/{y}', 'my'), (f'{mn} {y}', 'month-year')]
LAYOUTS = ['one-col', 'two-col', 'dates-right', 'dates-below', 'label-above', 'sidebar', 'table-borderless', 'table-bordered']
def make(n, out):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    os.makedirs(out, exist_ok=True); rnd = random.Random(7); man = []
    for i in range(n):
        lay = LAYOUTS[i % len(LAYOUTS)]; fn = f'{out}/d{i:04d}.pdf'; c = canvas.Canvas(fn, pagesize=A4); W, H = A4
        items = []  # (kind, text) truth
        k = rnd.randint(3, 6); y = H - 70; x0 = 50 if lay != 'sidebar' else 190
        c.setFont('Helvetica-Bold', 18); c.drawString(x0, y, f'Person {i} Name'); y -= 24
        em = f'p{i}@example.org'; ph = f'+1 (555) 01{i%100:02d}-{rnd.randint(1000,9999)}'; url = f'https://example.org/u/{i}'
        c.setFont('Helvetica', 10); c.drawString(x0, y, f'{em}   {ph}   {url}'); y -= 30
        items += [('email', em), ('url', url), ('phone', ph)]
        for j in range(k):
            a = (rnd.randint(2008, 2022), rnd.randint(1, 12), rnd.randint(1, 28)); f1, kind = rnd.choice(forms(a))
            title = f'Role {j} at Company {i}-{j}'; c.setFont('Helvetica-Bold', 11)
            if lay in ('dates-right', 'two-col', 'sidebar'):
                c.drawString(x0, y, title); c.setFont('Helvetica', 10); c.drawRightString(W-50, y, f1); y -= 15
            elif lay == 'dates-below':
                c.drawString(x0, y, title); y -= 13; c.setFont('Helvetica', 10); c.drawString(x0, y, f1); y -= 15
            elif lay == 'label-above':
                c.setFont('Helvetica', 8); c.drawString(x0, y, 'DATE'); y -= 11; c.setFont('Helvetica-Bold', 11); c.drawString(x0, y, f1); y -= 14; c.drawString(x0, y, title); y -= 16
            else:
                c.drawString(x0, y, title); c.setFont('Helvetica', 10); c.drawString(x0+300, y, f1)
                if lay == 'table-bordered': c.rect(x0-4, y-4, 460, 16)
                y -= 20
            items.append(('date', f1)); items.append(('row', title)); items.append(('pair', title + '\u0001' + f1))
            for b in range(rnd.randint(1, 3)):
                c.setFont('Helvetica', 10); c.drawString(x0+12, y, f'• Did thing {b} of job {j}'); y -= 13; items.append(('bullet', f'Did thing {b} of job {j}'))
            y -= 8
        c.save(); man.append({'file': fn, 'layout': lay, 'truth': items})
    json.dump(man, open(f'{out}/manifest.json', 'w'))
# ---- adapters: each returns plain text lines in reading order
def t_pdfplumber(f):
    import pdfplumber
    with pdfplumber.open(f) as p: return '\n'.join((pg.extract_text() or '') for pg in p.pages)
def t_pdfminer(f):
    from pdfminer.high_level import extract_text; return extract_text(f)
def t_pypdf(f):
    import pypdf; return '\n'.join((pg.extract_text() or '') for pg in pypdf.PdfReader(f).pages)
def t_pdfium(f):
    import pypdfium2 as p; d = p.PdfDocument(f); return '\n'.join(d[i].get_textpage().get_text_range() for i in range(len(d)))
def t_pymupdf(f):
    import fitz; return '\n'.join(pg.get_text() for pg in fitz.open(f))
TOOLS = {'pdfplumber': t_pdfplumber, 'pdfminer': t_pdfminer, 'pypdf': t_pypdf, 'pypdfium2': t_pdfium, 'pymupdf': t_pymupdf}
def score(text, truth):
    norm = lambda s: re.sub(r'\s+', ' ', s).strip(); t = norm(text); res = {}
    for kind, val in truth:
        r = res.setdefault(kind, [0, 0]); r[1] += 1
        if kind == 'pair':
            a, b = (norm(v) for v in val.split('\u0001')); i, j = t.find(a), t.find(b)
            if i >= 0 and j >= 0 and abs(j - (i + len(a) if j > i else i)) < 45 and not any(re.search(r'Role \d+ at', t[min(i+len(a), j):max(i, j)]) for _ in [0]): r[0] += 1
        elif norm(val) in t: r[0] += 1
    # a date only counts when it is still beside its row title (rows keep dates with their title, any layout)
    return res
def run(dirp, shard, of, out):
    man = json.load(open(f'{dirp}/manifest.json')); mine = man[shard::of]; agg = {}
    for tn, fn in TOOLS.items():
        try: fn(mine[0]['file'])
        except Exception as e: agg[tn] = {'error': str(e)[:200]}; continue
        a = agg.setdefault(tn, {'by_kind': {}, 'by_layout': {}, 'sec': 0.0}); t0 = time.time()
        for d in mine:
            try: txt = fn(d['file'])
            except Exception: txt = ''
            for kind, (ok, tot) in score(txt, d['truth']).items():
                for key, b in (('by_kind', kind), ('by_layout', d['layout'] + ':' + kind)):
                    x = a[key].setdefault(b, [0, 0]); x[0] += ok; x[1] += tot
        a['sec'] = round(time.time() - t0, 2)
    json.dump(agg, open(out, 'w'))
def merge(files):
    tot = {}
    for f in files:
        for tn, a in json.load(open(f)).items():
            if 'error' in a: tot.setdefault(tn, {'error': a['error']}); continue
            t = tot.setdefault(tn, {'by_kind': {}, 'by_layout': {}, 'sec': 0})
            t['sec'] += a['sec']
            for key in ('by_kind', 'by_layout'):
                for b, (ok, n) in a[key].items():
                    x = t[key].setdefault(b, [0, 0]); x[0] += ok; x[1] += n
    kinds = sorted({k for t in tot.values() for k in t.get('by_kind', {})})
    print('| tool | ' + ' | '.join(kinds) + ' | seconds |\n|---|' + '---|' * (len(kinds) + 1))
    for tn, t in tot.items():
        if 'error' in t: print(f'| {tn} | ' + 'not run: ' + t['error'] + ' |'); continue
        print(f'| {tn} | ' + ' | '.join(f"{100*t['by_kind'][k][0]/max(1,t['by_kind'][k][1]):.1f}%" if k in t['by_kind'] else '-' for k in kinds) + f" | {t['sec']:.1f} |")
    json.dump(tot, open('merged.json', 'w'))
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('files', nargs='*'); ap.add_argument('--n', type=int, default=400); ap.add_argument('--dir', default='work')
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--of', type=int, default=20); ap.add_argument('--out', default='shard.json'); a = ap.parse_args()
    if a.cmd == 'make': make(a.n, a.dir)
    elif a.cmd == 'run': run(a.dir, a.shard, a.of, a.out)
    elif a.cmd == 'merge': merge(a.files)
