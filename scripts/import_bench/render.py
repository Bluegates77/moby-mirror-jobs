"""Renderers: content model -> real files. PDF has many layouts; the rest follow each format's own structure (real headings, list styles, merged cells, link relationships, date controls)."""
import io, os, csv, html as H, base64, random, datetime as dt
from corpus import *
DJV = '/usr/share/fonts/truetype/dejavu/'
def _fonts():
    from reportlab.pdfbase import pdfmetrics; from reportlab.pdfbase.ttfonts import TTFont
    try:
        pdfmetrics.registerFont(TTFont('DJ', DJV + 'DejaVuSans.ttf')); pdfmetrics.registerFont(TTFont('DJ-B', DJV + 'DejaVuSans-Bold.ttf')); return True
    except Exception: return False
def pdf(path, B, o, rnd, i):
    from reportlab.pdfgen import canvas; from reportlab.lib.utils import simpleSplit, ImageReader; from reportlab.pdfbase.pdfmetrics import stringWidth as sw
    dj = _fonts(); fam = o.get('font', 'H'); fam = 'D' if (fam == 'D' and dj) else ('H' if fam == 'D' else fam)
    F, FB = {'H': ('Helvetica', 'Helvetica-Bold'), 'T': ('Times-Roman', 'Times-Bold'), 'D': ('DJ', 'DJ-B')}[fam]
    if any(b[0] == 'he' for b in B) and dj: F, FB = 'DJ', 'DJ-B'
    W, Hh = 595, 842; M = 50; size = o.get('size', 10); cols = o.get('cols', 1); gap = 18
    c = canvas.Canvas(path, pagesize=(W, Hh)); pages = [1]
    if o.get('rot'): c.setPageRotation(o['rot'])
    colw = (W - 2 * M - gap * (cols - 1)) / cols; side = o.get('sidebar')
    def X(k): return M + k * (colw + gap)
    st = {'col': 0, 'y': Hh - M - (14 if o.get('hf') else 0)}; bottom = M + (14 if o.get('hf') else 0)
    def chrome():
        if o.get('watermark'):
            c.saveState(); c.setFillGray(.88); c.setFont('Helvetica-Bold', 70); c.translate(W / 2, Hh / 2); c.rotate(45); c.drawCentredString(0, 0, 'DRAFT COPY'); c.restoreState()
        if o.get('hf'):
            c.setFont('Helvetica', 8); c.setFillGray(.4); c.drawString(M, Hh - 30, f'Confidential header {i}'); c.drawRightString(W - M, 30, f'Page {pages[0]}'); c.setFillGray(0)
    chrome()
    def left(): return X(st['col']) if not side else (M if st['col'] == -1 else 280)
    def width(): return colw if not side else (215 if st['col'] == -1 else W - 280 - M)
    def need(h):
        if st['y'] - h < bottom:
            if not side and st['col'] + 1 < cols: st['col'] += 1; st['y'] = Hh - M - (14 if o.get('hf') else 0)
            else:
                c.showPage(); pages[0] += 1; st['col'] = 0 if not side else 0; st['y'] = Hh - M - (14 if o.get('hf') else 0)
                if o.get('rot'): c.setPageRotation(o['rot'])
                chrome()
        return left(), width()
    def text(x, y, s, f, sz, right=False, track=0):
        if track:
            c.saveState(); t = c.beginText(x, y); t.setFont(f, sz); t.setCharSpace(track); t.textOut(s); c.drawText(t); c.restoreState()
        else:
            c.setFont(f, sz); (c.drawRightString if right else c.drawString)(x, y, s)
    def wrap(s, f, sz, w): return simpleSplit(s, f, sz, w)
    def sep_bullet(): return o.get('glyph_sep', True)
    sidebar_n = 3 if side else 0
    for bi, b in enumerate(B):
        k = b[0]
        if side and bi == 0: st['col'] = -1
        if side and bi == sidebar_n: st['col'] = 0; st['y'] = Hh - M
        x, w = left(), width()
        if k == 'h':
            sz = {1: 20, 2: 14}.get(b[1], 12) if size >= 9 else size + 2; hl = wrap(b[2], FB, sz, w - 6); x, w = need(len(hl) * (sz + 2) + 14)
            if o.get('inverse') and b[1] == 2:
                c.setFillGray(.15); c.rect(x - 3, st['y'] - sz - 2, w + 6, (sz + 2) * len(hl) + 6, fill=1, stroke=0); c.setFillGray(1)
            for ln in hl:
                text(x, st['y'] - sz, ln, FB, sz, track=2.5 if (o.get('track') and b[1] == 2 and sw(ln, FB, sz) + 2.5 * len(ln) < w) else 0); st['y'] -= sz + 2
            c.setFillGray(0); st['y'] -= 10
        elif k in ('p', 'he'):
            if k == 'he':
                from bidi.algorithm import get_display; s = get_display(b[1]); x, w = need(size + 6); text(x + w, st['y'] - size, s, 'DJ', size, right=True); st['y'] -= size + 8; continue
            ls = wrap(b[1], F, size, w - (8 if o.get('boxed') else 0)); h = len(ls) * (size + 3) + 6; x, w = need(h)
            if o.get('boxed'): c.rect(x - 4, st['y'] - h + 2, w + 8, h, stroke=1, fill=0)
            for ln in ls: text(x + (4 if o.get('boxed') else 0), st['y'] - size, ln, F, size); st['y'] -= size + 3
            st['y'] -= 6
        elif k == 'contact':
            items = b[1]; one = ' ' * 3 .join(items) if False else '   '.join(items)
            if sw(one, F, size) <= w: x, w = need(size + 8); text(x, st['y'] - size, one, F, size); st['y'] -= size + 10
            else:
                for it in items: x, w = need(size + 4); text(x, st['y'] - size, it, F, size); st['y'] -= size + 3
                st['y'] -= 6
        elif k == 'row':
            title, ds, place = b[1], b[2], b[3]; mode = o.get('row', 'right') if (w > 330 or o.get('row') in ('below', 'above')) else 'below'
            tl = wrap(title, FB, size + 1, w); x, w = need(len(tl) * (size + 4) + 2 * (size + 4))
            if mode == 'right':
                text(x, st['y'] - size, title, FB, size + 1); text(x + w, st['y'] - size, ds, F, size, right=True); st['y'] -= size + 4; text(x, st['y'] - size, place, F, size - 1); st['y'] -= size + 5
            elif mode == 'below':
                text(x, st['y'] - size, title, FB, size + 1); st['y'] -= size + 3; text(x, st['y'] - size, ds + '   ' + place, F, size - 1); st['y'] -= size + 6
            elif mode == 'above':
                text(x, st['y'] - size + 1, ds, F, size - 2); st['y'] -= size + 1; text(x, st['y'] - size, title, FB, size + 1); st['y'] -= size + 3; text(x, st['y'] - size, place, F, size - 1); st['y'] -= size + 6
            else:
                if mode == 'cellborder': c.rect(x - 3, st['y'] - 2 * size - 6, w + 6, 2 * size + 8, stroke=1, fill=0)
                text(x, st['y'] - size, title, FB, size + 1); text(x + .6 * w, st['y'] - size, ds, F, size); st['y'] -= size + 4; text(x, st['y'] - size, place, F, size - 1); st['y'] -= size + 7
        elif k == 'bul':
            ind = 12 + 14 * b[2]; ls = wrap(b[1], F, size, w - ind - 6); x, w = need(len(ls) * (size + 3) + 3)
            g = '•' if b[2] == 0 else '-'
            if sep_bullet(): text(x + ind - 10, st['y'] - size, g, F if fam != 'T' else F, size)
            else: ls[0] = g + ' ' + ls[0]
            for ln in ls: text(x + ind, st['y'] - size, ln, F, size); st['y'] -= size + 3
            st['y'] -= 2
        elif k == 'tbl':
            g, sp = b[1], b[2]; R, C = len(g), len(g[0]); rh = 16; x, w = need(R * rh + 8); cw = w / C; tsz = min(8.5, cw / (len('c999t9r9c9') * .56)); y0 = st['y']
            origin = {(r0, c0): (r0, c0, r1, c1) for (r0, c0, r1, c1) in sp}; skip = set()
            for (r0, c0, r1, c1) in sp:
                for r in range(r0, r1 + 1):
                    for cc in range(c0, c1 + 1):
                        if (r, cc) != (r0, c0): skip.add((r, cc))
            order_ = [(r, cc) for cc in range(C) for r in range(R)] if o.get('colmajor') else [(r, cc) for r in range(R) for cc in range(C)]
            for (r, cc) in order_:
                if (r, cc) in skip: continue
                r1, c1 = (origin[(r, cc)][2], origin[(r, cc)][3]) if (r, cc) in origin else (r, cc)
                if o.get('bordered', True): c.rect(x + cc * cw, y0 - (r1 + 1) * rh, (c1 - cc + 1) * cw, (r1 - r + 1) * rh, stroke=1, fill=0)
                if g[r][cc]: text(x + cc * cw + 3, y0 - r * rh - 11, g[r][cc], F, tsz)
            st['y'] -= R * rh + 10
        elif k == 'img':
            iw, ih = b[1], b[2]; sc = min(1, w / iw, 120 / ih); x, w = need(ih * sc + 8)
            c.drawImage(ImageReader(io.BytesIO(img_png(rnd, iw, ih, b[3]))), x, st['y'] - ih * sc, iw * sc, ih * sc); st['y'] -= ih * sc + 8
        elif k == 'link':
            s1, s2 = 'See ', ' for details.'; x, w = need(size + 8); text(x, st['y'] - size, s1, F, size); a = sw(s1, F, size)
            c.setFillColorRGB(0, 0, .8); text(x + a, st['y'] - size, b[1], F, size); wa = sw(b[1], F, size); c.setFillGray(0)
            c.linkURL(b[2], (x + a, st['y'] - size - 2, x + a + wa, st['y'] - size + size), relative=0); text(x + a + wa, st['y'] - size, s2, F, size); st['y'] -= size + 10
        elif k == 'chart':
            pngb = b[1]; from PIL import Image; iw, ih = Image.open(io.BytesIO(pngb)).size; sc = min(1, w / iw, 200 / ih); x, w = need(ih * sc + 8)
            c.drawImage(ImageReader(io.BytesIO(pngb)), x, st['y'] - ih * sc, iw * sc, ih * sc); st['y'] -= ih * sc + 8
    c.save(); return pages[0]
def docx(path, B, o, rnd, i):
    import docx as D; from docx.shared import Inches; from docx.enum.text import WD_TAB_ALIGNMENT; from docx.oxml import parse_xml; from docx.oxml.ns import nsdecls, qn
    d = D.Document(); d.core_properties.title = f'Doc {i}'; mode = o.get('row', 'tab')
    def link(par, text, url):
        r_id = par.part.relate_to(url, 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink', is_external=True)
        h = parse_xml(f'<w:hyperlink {nsdecls("w")} xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" r:id="{r_id}"><w:r><w:rPr><w:rStyle w:val="Hyperlink"/></w:rPr><w:t>{H.escape(text)}</w:t></w:r></w:hyperlink>'); par._p.append(h)
    for b in B:
        k = b[0]
        if k == 'h': d.add_heading(b[2], level=b[1])
        elif k in ('p', 'he'): d.add_paragraph(b[1])
        elif k == 'contact': d.add_paragraph('   '.join(b[1]))
        elif k == 'row':
            p = d.add_paragraph(); p.paragraph_format.tab_stops.add_tab_stop(Inches(6.0), WD_TAB_ALIGNMENT.RIGHT); p.add_run(b[1]).bold = True; p.add_run('\t')
            if mode == 'sdt':
                iso = None
                for t in (b[2],): pass
                p._p.append(parse_xml(f'<w:sdt {nsdecls("w")}><w:sdtPr><w:date><w:dateFormat w:val="MMM d, yyyy"/><w:lid w:val="en-US"/><w:storeMappedDataAs w:val="dateTime"/><w:calendar w:val="gregorian"/></w:date></w:sdtPr><w:sdtContent><w:r><w:t>{H.escape(b[2])}</w:t></w:r></w:sdtContent></w:sdt>'))
            else: p.add_run(b[2])
            d.add_paragraph(b[3])
        elif k == 'bul': d.add_paragraph(b[1], style='List Bullet' if b[2] == 0 else 'List Bullet 2')
        elif k == 'tbl':
            g, sp = b[1], b[2]; t = d.add_table(rows=len(g), cols=len(g[0])); t.style = 'Table Grid'
            for r, row in enumerate(g):
                for cc, v in enumerate(row): t.cell(r, cc).text = v
            for (r0, c0, r1, c1) in sp: t.cell(r0, c0).merge(t.cell(r1, c1))
        elif k == 'img': d.add_picture(io.BytesIO(img_png(rnd, b[1], b[2], b[3])), width=Inches(min(5, b[1] / 96)))
        elif k == 'link': p = d.add_paragraph('See '); link(p, b[1], b[2]); p.add_run(' for details.')
    d.save(path)
def pptx(path, B, o, rnd, i):
    from pptx import Presentation; from pptx.util import Inches, Pt; from pptx.oxml.ns import qn; from lxml import etree
    P = Presentation(); slide = None; y = 1.4
    def new(title):
        nonlocal slide, y
        slide = P.slides.add_slide(P.slide_layouts[5]); slide.shapes.title.text = title; y = 1.5
    def tb(h=.5):
        nonlocal y
        s = slide.shapes.add_textbox(Inches(.6), Inches(y), Inches(8.6), Inches(h)); y += h + .1; return s.text_frame
    pend = []
    def flush():
        nonlocal pend, y
        if not pend: return
        tf = tb(.4 * len(pend)); tf.word_wrap = True
        for n, (t, lv) in enumerate(pend):
            p = tf.paragraphs[0] if n == 0 else tf.add_paragraph(); p.text = t; p.level = lv
            pPr = p._p.get_or_add_pPr(); pPr.set('marL', str(342900 + 342900 * lv)); pPr.set('indent', '-342900'); bu = etree.SubElement(pPr, qn('a:buChar')); bu.set('char', '•')
        pend = []
    for b in B:
        k = b[0]
        if k == 'bul': pend.append((b[1], b[2])); continue
        flush()
        if k == 'h': new(b[2])
        else:
            if slide is None: new(f'Deck {i}')
            if y > 6.3: new(f'Deck {i} cont. {int(y*10)}')
            if k in ('p', 'he'): tf = tb(.5); tf.text = b[1]
            elif k == 'contact': tf = tb(.4); tf.text = '   '.join(b[1])
            elif k == 'row': tf = tb(.6); tf.text = b[1] + '    ' + b[2]; tf.add_paragraph().text = b[3]
            elif k == 'tbl':
                g, sp = b[1], b[2]; gf = slide.shapes.add_table(len(g), len(g[0]), Inches(.6), Inches(y), Inches(8.6), Inches(.3 * len(g))); t = gf.table
                for r, row in enumerate(g):
                    for cc, v in enumerate(row): t.cell(r, cc).text = v
                for (r0, c0, r1, c1) in sp: t.cell(r0, c0).merge(t.cell(r1, c1))
                y += .3 * len(g) + .3
            elif k == 'img': slide.shapes.add_picture(io.BytesIO(img_png(rnd, b[1], b[2], b[3])), Inches(.6), Inches(y), Inches(min(3, b[1] / 96)), Inches(min(3, b[1] / 96) * b[2] / b[1])); y += 2.2
            elif k == 'link': tf = tb(.4); p = tf.paragraphs[0]; p.add_run().text = 'See '; r = p.add_run(); r.text = b[1]; r.hyperlink.address = b[2]; p.add_run().text = ' for details.'
    flush(); P.save(path)
def html(path, B, o, rnd, i):
    out = ['<!doctype html><html><head><meta charset="utf-8"><title>Doc %d</title><style>.r{display:flex;justify-content:space-between}</style><script>var junk="SCRIPT_NOISE_%d 2001-01-01";</script></head><body><nav>Home About Contact</nav><!-- COMMENT_NOISE_%d -->' % (i, i, i)]
    ul = 0; mode = o.get('row', 'flex')
    def close(to):
        nonlocal ul
        while ul > to: out.append('</ul>'); ul -= 1
    for b in B:
        k = b[0]
        if k != 'bul': close(0)
        if k == 'h': out.append(f'<h{b[1]}>{H.escape(b[2])}</h{b[1]}>')
        elif k in ('p', 'he'): out.append(f'<p>{H.escape(b[1])}</p>')
        elif k == 'contact': out.append(f'<p>{H.escape(b[1][0])} {H.escape(b[1][1])} <a href="{H.escape(b[1][2])}">{H.escape(b[1][2])}</a></p>')
        elif k == 'row':
            if mode == 'table': out.append(f'<table><tr><td><b>{H.escape(b[1])}</b></td><td>{H.escape(b[2])}</td></tr><tr><td colspan="2">{H.escape(b[3])}</td></tr></table>')
            else: out.append(f'<div class="r"><strong>{H.escape(b[1])}</strong><span>{H.escape(b[2])}</span></div><div>{H.escape(b[3])}</div>')
        elif k == 'bul':
            while ul < b[2] + 1: out.append('<ul>'); ul += 1
            close(b[2] + 1); out.append(f'<li>{H.escape(b[1])}</li>')
        elif k == 'tbl':
            g, sp = b[1], b[2]; sk = set(); org = {}
            for (r0, c0, r1, c1) in sp:
                org[(r0, c0)] = (r1 - r0 + 1, c1 - c0 + 1)
                for r in range(r0, r1 + 1):
                    for cc in range(c0, c1 + 1):
                        if (r, cc) != (r0, c0): sk.add((r, cc))
            out.append('<table border="1">')
            for r, row in enumerate(g):
                out.append('<tr>' + ''.join((f'<td rowspan="{org[(r,cc)][0]}" colspan="{org[(r,cc)][1]}">' if (r, cc) in org else '<td>') + H.escape(v) + '</td>' for cc, v in enumerate(row) if (r, cc) not in sk) + '</tr>')
            out.append('</table>')
        elif k == 'img': out.append(f'<img alt="pic {b[3]}" width="{b[1]}" height="{b[2]}" src="data:image/png;base64,{base64.b64encode(img_png(rnd, b[1], b[2], b[3])).decode()}">')
        elif k == 'link': out.append(f'<p>See <a href="{b[2]}">{H.escape(b[1])}</a> for details.</p>')
    close(0); out.append('</body></html>'); open(path, 'w', encoding='utf-8').write('\n'.join(out))
def md(path, B, o, rnd, i):
    out = []
    for b in B:
        k = b[0]
        if k == 'h': out.append('#' * b[1] + ' ' + b[2])
        elif k in ('p', 'he'): out.append(b[1])
        elif k == 'contact': out.append('   '.join(b[1]))
        elif k == 'row': out.append(f'**{b[1]}** — {b[2]}  \n{b[3]}')
        elif k == 'bul': out.append('  ' * b[2] + '- ' + b[1])
        elif k == 'tbl':
            g = b[1]; out.append('| ' + ' | '.join(g[0]) + ' |\n|' + '---|' * len(g[0]) + '\n' + '\n'.join('| ' + ' | '.join(r) + ' |' for r in g[1:]))
        elif k == 'link': out.append(f'See [{b[1]}]({b[2]}) for details.')
    text = ''
    for n, blk in enumerate(out):
        text += blk + ('\n' if (n + 1 < len(out) and B[n][0] == 'bul' and B[n + 1][0] == 'bul') else '\n\n')
    open(path, 'w', encoding='utf-8').write(text)
def xlsx(path, rnd, i):
    import xlsxwriter; wb = xlsxwriter.Workbook(path); ws = wb.add_worksheet('Data'); G = []; typed = []; prs = []; order = []; links = []
    fm = {'yyyy-mm-dd': lambda d: d.strftime('%Y-%m-%d'), 'mmm d, yyyy': lambda d: f'{d.strftime("%b")} {d.day}, {d.year}', 'dd/mm/yyyy': lambda d: d.strftime('%d/%m/%Y'), 'd-mmm-yy': lambda d: f'{d.day}-{d.strftime("%b")}-{d.strftime("%y")}', 'mm/yyyy': lambda d: d.strftime('%m/%Y')}
    dfmt = rnd.choice(list(fm)); mfmt = rnd.choice(['$#,##0.00', '#,##0.00']); tfmt = rnd.choice(['h:mm AM/PM', 'hh:mm']); N = rnd.randint(5, 10)
    title = f'Report {i} {rnd.choice(["Q1", "Q2", "Annual"])}'; ws.merge_range(0, 0, 0, 5, title, wb.add_format({'bold': True}))
    G.append([title] + [''] * 5); G.append([''] * 6); hdr = ['ID', 'Date', 'Amount', 'Share', 'Time', 'Link']; ws.write_row(2, 0, hdr); G.append(hdr)
    used = set(); total = 0
    for r in range(N):
        while True:
            d = dt.date(rnd.randint(1995, 2026), rnd.randint(1, 12), rnd.randint(1, 28)); ds = fm[dfmt](d)
            if ds not in used: used.add(ds); break
        amt = rnd.randint(100, 99999) + rnd.randint(1, 9) / 10 + rnd.randint(1, 9) / 100; sh = rnd.randint(1, 999) / 1000; h, mi = rnd.randint(0, 23), rnd.choice([0, 15, 30, 45])
        tds = (f'{(h % 12) or 12}:{mi:02d} {"AM" if h < 12 else "PM"}' if tfmt == 'h:mm AM/PM' else f'{h:02d}:{mi:02d}')
        amt = round(amt, 2); ms = ('$' if mfmt[0] == '$' else '') + f'{amt:,.2f}'; ps = f'{sh*100:.1f}%'; idt = f'ID{i}-{r}'; url = f'https://data.example.org/{i}/{r}'; lt = f'open {i}-{r}'
        row = 3 + r; ws.write(row, 0, idt); ws.write_datetime(row, 1, dt.datetime(d.year, d.month, d.day), wb.add_format({'num_format': dfmt})); ws.write_number(row, 2, amt, wb.add_format({'num_format': mfmt}))
        ws.write_number(row, 3, sh, wb.add_format({'num_format': '0.0%'})); ws.write_number(row, 4, (h * 60 + mi) / 1440, wb.add_format({'num_format': tfmt})); ws.write_url(row, 5, url, string=lt)
        G.append([idt, ds, ms, ps, tds, lt]); order.append(idt); prs.append((idt, ds)); links.append((lt, url)); total += amt
        iso = d.isoformat() if dfmt != 'mm/yyyy' else d.isoformat()
        typed += [{'kind': 'date', 'text': ds, 'val': iso}, {'kind': 'money', 'text': ms, 'val': f'{amt}'}, {'kind': 'percent', 'text': ps, 'val': f'{sh}'}, {'kind': 'time', 'text': tds}]
    tot = round(total, 2); tms = ('$' if mfmt[0] == '$' else '') + f'{tot:,.2f}'; ws.write(3 + N, 1, 'Total'); ws.write_formula(3 + N, 2, f'=SUM(C4:C{3+N})', wb.add_format({'num_format': mfmt}), tot); G.append(['', 'Total', tms, '', '', '']); typed.append({'kind': 'money', 'text': tms, 'val': f'{tot}'})
    iw, ih = rnd.randint(60, 120), rnd.randint(40, 90); ws.insert_image(3 + N + 2, 1, 'x.png', {'image_data': io.BytesIO(img_png(rnd, iw, ih, 0))})
    wb.close()
    # typed dates in the mm/yyyy format lose the day: their ISO value is not recoverable from the display, so the value metric must not be asked for it
    if dfmt == 'mm/yyyy':
        for t in typed:
            if t['kind'] == 'date': t.pop('val', None)
    return {'typed': typed, 'pairs': prs, 'order': order, 'tables': [G], 'spans': [[(0, 0, 0, 5)]], 'images': [(iw, ih)], 'links': links}
def csvf(path, rnd, i):
    delim = rnd.choice([',', ';', '\t']); enc = rnd.choice(['utf-8', 'utf-8-sig']); N = rnd.randint(5, 12); rows = [['ID', 'Date', 'Amount', 'City', 'Note']]; typed = []; prs = []; order = []; used = set()
    for r in range(N):
        while True:
            ds, iso = rdate(rnd)
            if ds not in used: used.add(ds); break
        m = rmoney(rnd); city = rnd.choice(['Berlin, Germany', 'Lagos', 'Austin, TX']); note = rnd.choice(['plain', 'two\nlines', 'has "quotes"', 'semi;colon'])
        idt = f'ID{i}-{r}'; rows.append([idt, ds, m, city, note]); typed += [{'kind': 'date', 'text': ds, 'val': iso}, {'kind': 'money', 'text': m}]; prs.append((idt, ds)); order.append(idt)
    with open(path, 'w', encoding=enc, newline='') as f: csv.writer(f, delimiter=delim).writerows(rows)
    return {'typed': typed, 'pairs': prs, 'order': order, 'tables': [[[c.replace('\n', ' ') if False else c for c in r] for r in rows]], 'spans': [[]]}
