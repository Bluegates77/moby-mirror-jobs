"""Builds the whole corpus + manifest. Variants are named so the report can say WHICH situation each tool fails in."""
import os, io, json, random, sys
import corpus as C, render as R
PDF_VARIANTS = [  # (name, options)
    ('one-col', {}), ('two-col', {'cols': 2, 'row': 'below'}), ('three-col', {'cols': 3, 'size': 8.5, 'row': 'below', 'tables': False}), ('sidebar', {'sidebar': True}),
    ('rows-right', {'row': 'right'}), ('rows-below', {'row': 'below'}), ('rows-above', {'row': 'above'}), ('rows-cell', {'row': 'cell'}), ('rows-cellborder', {'row': 'cellborder'}),
    ('rot90', {'rot': 90}), ('small-font', {'size': 6.5}), ('watermark', {'watermark': True}), ('header-footer-multipage', {'hf': True, 'long': True, 'sections': 3}),
    ('merged-table', {'merges': True}), ('table-colmajor', {'colmajor': True}), ('table-borderless', {'bordered': False}), ('tracking-headings', {'track': True}), ('boxed', {'boxed': True}),
    ('inverse-headings', {'inverse': True}), ('images', {'images': 3}), ('links', {'links': 2}), ('serif', {'font': 'T'}), ('dejavu', {'font': 'D'}),
    ('lang-fr', {'lang': 'fr'}), ('lang-de', {'lang': 'de'}), ('lang-es', {'lang': 'es'}), ('hebrew', {'hebrew': True, 'font': 'D'}), ('bullets-inline', {'glyph_sep': False}),
    ('chart-vector', {'chart': 'vec'}), ('chart-image', {'chart': 'img'}), ('dense', {'long': True, 'sections': 4, 'size': 8, 'cols': 2, 'row': 'below'})]
def split_of(i): return 'dev' if i % 5 < 3 else 'test'
def add_chart_page(path, o, rnd, i, kind):
    from pypdf import PdfReader, PdfWriter
    vec, png, strs = C.chart_png_pdf(rnd, i, rnd.choice(['line', 'bar'])); return vec, png, strs
def make(n, out):
    os.makedirs(out, exist_ok=True); rnd = random.Random(20261215); man = []; idx = 0
    def add(kind, variant, file, truth, **kw):
        nonlocal idx
        man.append({'id': idx, 'kind': kind, 'variant': variant, 'split': split_of(idx), 'file': os.path.relpath(file, out), 'truth': truth, **kw}); idx += 1
    # --- digital PDFs
    npdf = int(n * .40)
    for k in range(npdf):
        name, o = PDF_VARIANTS[k % len(PDF_VARIANTS)]; o = dict(o); o.setdefault('glyph_sep', rnd.random() < .6); i = idx; ch = o.pop('chart', None)
        o['images'] = o.get('images', 0)
        B, typed, prs = C.make_content(rnd, i, o); extra_truth = {}
        if ch == 'img':
            vec, png, strs = C.chart_png_pdf(rnd, i, 'bar'); B.append(('chart', png)); from PIL import Image; extra_truth = {'chart': strs, 'images': [Image.open(io.BytesIO(png)).size]}
        p = f'{out}/p{i:05d}.pdf'; pages = R.pdf(p, B, o, rnd, i)
        if ch == 'vec':
            from pypdf import PdfReader, PdfWriter; vec, png, strs = C.chart_png_pdf(rnd, i, rnd.choice(['line', 'bar'])); w = PdfWriter(); w.append(PdfReader(p)); w.append(PdfReader(io.BytesIO(vec))); w.write(p); extra_truth = {'chart': strs}; pages += 1
        t = C.truth_of(B, typed, prs); t.update(extra_truth)
        if 'images' in extra_truth and not o.get('images'): t['images'] = extra_truth['images']
        elif 'images' in extra_truth: t['images'] = t.get('images', []) + extra_truth['images']
        add('pdf', name, p, t, pages=pages)
    # --- scans and photos made from single-page digital PDFs (same truth)
    from scans import make_scans
    srcs = [m for m in man if m['kind'] == 'pdf' and m['pages'] == 1 and m['variant'] in ('one-col', 'rows-right', 'rows-below', 'rows-above', 'serif', 'dejavu', 'two-col', 'merged-table', 'small-font', 'lang-fr', 'lang-de', 'sidebar')]
    nscan = int(n * .12)
    for k, (fn, variant, ext) in enumerate(make_scans(out, srcs, nscan, rnd)):
        src = srcs[k % len(srcs)]; t = {kk: v for kk, v in src['truth'].items() if kk in ('typed', 'pairs', 'order', 'tables', 'spans', 'heads', 'buls')}
        t['tables'] = []; t.pop('spans', None)  # table cell positions are not scored on scans (no layout engine is asked of OCR tools)
        t['fuzzy'] = True; t['full'] = C.truth_of_full(src['truth']); add('scan', variant, fn, t, source=src['id'])
    # --- office / web / text
    def office(kind, ext, fn, count, opts_for):
        for k in range(count):
            o = opts_for(k); i = idx; B, typed, prs = C.make_content(rnd, i, o); p = f'{out}/{kind[0]}{i:05d}.{ext}'; fn(p, B, o, rnd, i); t = C.truth_of(B, typed, prs); name = o.pop('_v')
            if kind == 'pptx': t['heads'] = [(None, h[1]) for h in t['heads']]
            if kind in ('html',): t['forbid'] = [f'SCRIPT_NOISE_{i}', f'COMMENT_NOISE_{i}']
            if kind in ('md',): t.pop('images', None)
            add(kind, name, p, t)
    def dopts(k):
        v = [('plain', {}), ('merged', {'merges': True}), ('images-links', {'images': 2, 'links': 2}), ('date-controls', {'row': 'sdt'}), ('lang-fr', {'lang': 'fr'}), ('hebrew', {'hebrew': True}), ('long', {'long': True, 'sections': 3})][k % 7]; return {**v[1], '_v': v[0]}
    office('docx', 'docx', R.docx, int(n * .08), dopts)
    office('pptx', 'pptx', R.pptx, int(n * .05), lambda k: {**[('plain', {}), ('merged', {'merges': True}), ('images-links', {'images': 1, 'links': 2}), ('long', {'long': True})][k % 4][1], '_v': [('plain', 0), ('merged', 0), ('images-links', 0), ('long', 0)][k % 4][0]})
    office('html', 'html', R.html, int(n * .07), lambda k: {**[('flex-rows', {}), ('table-rows', {'row': 'table'}), ('merged', {'merges': True}), ('images-links', {'images': 2, 'links': 2}), ('lang-de', {'lang': 'de'})][k % 5][1], '_v': ['flex-rows', 'table-rows', 'merged', 'images-links', 'lang-de'][k % 5]})
    office('md', 'md', R.md, int(n * .03), lambda k: {**[('plain', {}), ('links', {'links': 2}), ('lang-es', {'lang': 'es'})][k % 3][1], '_v': ['plain', 'links', 'lang-es'][k % 3]})
    for k in range(int(n * .08)): i = idx; p = f'{out}/x{i:05d}.xlsx'; t = R.xlsx(p, rnd, i); add('xlsx', 'typed-cells', p, t)
    for k in range(int(n * .03)): i = idx; p = f'{out}/c{i:05d}.csv'; t = R.csvf(p, rnd, i); add('csv', 'quoted-cells', p, t)
    from hostile import make_hostile
    for fn, variant, kind in make_hostile(out, rnd): add('hostile', variant, fn, {}, ext=kind)
    json.dump(man, open(f'{out}/manifest.json', 'w')); return man
if __name__ == '__main__':
    m = make(int(sys.argv[1]), sys.argv[2]); import collections; print(len(m), dict(collections.Counter(x['kind'] for x in m)))
