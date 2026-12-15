"""Corpus: ONE content model per document (headings, paragraphs, rows, bullets, tables, images, links, charts, typed values), rendered to many formats and layouts.
The truth is derived from the content model, never from the rendering, so every renderer is held to the same answer. Seeded: same --n gives the same files.
All text is generated here (CC0). Real third-party files are added separately as a robustness-only set (see wild.py)."""
import os, io, json, random, datetime as dt, unicodedata
MON = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']
MON_FR = ['janvier', 'février', 'mars', 'avril', 'mai', 'juin', 'juillet', 'août', 'septembre', 'octobre', 'novembre', 'décembre']
MON_DE = ['Januar', 'Februar', 'März', 'April', 'Mai', 'Juni', 'Juli', 'August', 'September', 'Oktober', 'November', 'Dezember']
MON_ES = ['enero', 'febrero', 'marzo', 'abril', 'mayo', 'junio', 'julio', 'agosto', 'septiembre', 'octubre', 'noviembre', 'diciembre']
def ordn(d): return f'{d}th' if 10 <= d % 100 <= 20 else f'{d}' + {1: 'st', 2: 'nd', 3: 'rd'}.get(d % 10, 'th')
def date_forms(y, m, d, lang='en'):
    iso = f'{y}-{m:02d}-{d:02d}'
    if lang == 'fr': return [f'{d} {MON_FR[m-1]} {y}', f'{d:02d}/{m:02d}/{y}']
    if lang == 'de': return [f'{d}. {MON_DE[m-1]} {y}', f'{d:02d}.{m:02d}.{y}']
    if lang == 'es': return [f'{d} de {MON_ES[m-1]} de {y}', f'{d:02d}/{m:02d}/{y}']
    return [iso, f'{MON[m-1][:3]} {d}, {y}', f'{d} {MON[m-1]} {y}', f'{m:02d}/{y}', f'{MON[m-1]} {y}', f'{d:02d}.{m:02d}.{y}', f'{y}/{m:02d}/{d:02d}',
            f'{MON[m-1]} {ordn(d)}, {y}', f'{MON[m-1][:3]}. {d}, {y}', f'{d:02d}-{MON[m-1][:3]}-{y}']
def rdate(rnd, lang='en'):
    y, m, d = rnd.randint(1995, 2026), rnd.randint(1, 12), rnd.randint(1, 28)
    forms = date_forms(y, m, d, lang); k = rnd.randrange(len(forms))
    # a date form that drops the day (MM/YYYY, Month YYYY) has an ISO value of the 1st
    short = lang == 'en' and k in (3, 4)
    return forms[k], f'{y}-{m:02d}-{(1 if short else d):02d}'
def rtime(rnd):
    h, mi = rnd.randint(0, 23), rnd.choice([0, 5, 15, 30, 45])
    return rnd.choice([f'{h:02d}:{mi:02d}', f'{(h % 12) or 12}:{mi:02d} {"AM" if h < 12 else "PM"}', f'{h:02d}:{mi:02d} UTC+{rnd.randint(1, 9)}', f'{h:02d}:{mi:02d}:00'])
def rmoney(rnd):
    a, c = rnd.randint(10, 99999), rnd.randint(11, 99)
    s = f'{a:,}'
    return rnd.choice([f'${s}.{c}', f'USD {s}.{c}', f'£{s}.{c}', f'€{s.replace(",", ".")},{c}', f'{s.replace(",", " ")},{c} €', f'¥{s}'])
def rphone(rnd):
    return rnd.choice([f'+1 (555) 01{rnd.randint(0, 99):02d}-{rnd.randint(1000, 9999)}', f'+44 20 7946 {rnd.randint(1000, 9999)}', f'020 7946 {rnd.randint(1000, 9999)}', f'+49 30 {rnd.randint(100000, 999999)}', f'555-01{rnd.randint(0, 99):02d}'])
FIRST = ['Maryann', 'Ibrahim', 'Chen', 'Sofia', 'Kwame', 'Elena', 'Mateo', 'Aiko', 'Priya', 'Lars', 'Amara', 'Diego']
LAST = ['Nick', 'Okafor', 'Wei', 'Rossi', 'Mensah', 'Petrova', 'García', 'Tanaka', 'Raman', 'Berg', 'Diallo', 'Silva']
ROLES = ['Customer Success Manager', 'Data Analyst', 'Registered Nurse', 'Site Engineer', 'Research Fellow', 'Operations Lead', 'Pharmacist', 'Teacher']
HEB = ['שלום עולם', 'מחקר רפואי', 'בית חולים', 'תודה רבה']
def img_png(rnd, w, h, tag):
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (w, h), (rnd.randint(150, 255), rnd.randint(150, 255), rnd.randint(150, 255))); dr = ImageDraw.Draw(im)
    for _ in range(6): dr.rectangle([rnd.randint(0, w // 2), rnd.randint(0, h // 2), rnd.randint(w // 2, w), rnd.randint(h // 2, h)], outline=(rnd.randint(0, 120),) * 3, width=3)
    b = io.BytesIO(); im.save(b, 'PNG'); return b.getvalue()
def chart_png_pdf(rnd, i, kind):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    matplotlib.rcParams['pdf.fonttype'] = 42
    cats = [f'Cat{i}{c}' for c in 'ABCD']; a = [rnd.randint(5, 90) for _ in cats]; b = [rnd.randint(5, 90) for _ in cats]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    if kind == 'line': ax.plot(cats, a, label=f'Alpha{i}'); ax.plot(cats, b, label=f'Beta{i}')
    else:
        xs = range(len(cats)); ax.bar([x - .2 for x in xs], a, .4, label=f'Alpha{i}'); ax.bar([x + .2 for x in xs], b, .4, label=f'Beta{i}'); ax.set_xticks(list(xs)); ax.set_xticklabels(cats)
    ax.set_title(f'Revenue{i} by quarter'); ax.set_xlabel(f'Quarter{i}'); ax.set_ylabel(f'Units{i} (k)'); ax.legend(); fig.tight_layout()
    o = io.BytesIO(); fig.savefig(o, format='pdf'); p = io.BytesIO(); fig.savefig(p, format='png', dpi=130); plt.close(fig)
    return o.getvalue(), p.getvalue(), [f'Revenue{i} by quarter', f'Quarter{i}', f'Units{i} (k)', f'Alpha{i}', f'Beta{i}'] + cats
def make_content(rnd, i, o):
    """o: option dict (lang, long, tables, merges, images, links, chart, hebrew, ...). Returns (blocks, truth)."""
    lang = o.get('lang', 'en'); B = []; typed = []; prs = []; used = set()
    def uniq_date():
        while True:
            ds, iso = rdate(rnd, lang)
            if ds not in used: used.add(ds); return ds, iso
    def T(kind, text, val=None): typed.append({'kind': kind, 'text': text, **({'val': val} if val else {})}); return text
    name = f'{rnd.choice(FIRST)} {rnd.choice(LAST)}{i:04d}'
    B.append(('h', 1, name)); B.append(('p', f'{rnd.choice(ROLES)} profile {i}.0'))
    em = T('email', f'first.last+{i}@mail{i % 7}.example.org'); ph = T('phone', rphone(rnd)); ur = T('url', f'https://www.example.org/u/{i}?ref=cv&x={i % 9}')
    B.append(('contact', [em, ph, ur]))
    for s in range(o.get('sections', 2)):
        B.append(('h', 2, f'Section {i}.{s} {rnd.choice(["Experience", "Education", "Projects", "Awards"])}'))
        for j in range(rnd.randint(2, o.get('jobs', 3))):
            ds, iso = uniq_date(); title = f'Role {i}.{s}.{j} at Company {i}-{s}{j}'
            T('date', ds, iso); B.append(('row', title, ds, rnd.choice(['Berlin, Germany', 'Lagos, Nigeria', 'Austin, TX', 'Lyon, France']))); prs.append((title, ds))
            for b in range(rnd.randint(1, 3)):
                B.append(('bul', f'Delivered item {i}.{s}.{j}.{b} on schedule', 0))
                if rnd.random() < .4: B.append(('bul', f'Sub-point {i}.{s}.{j}.{b}x checked', 1))
        d2, iso2 = uniq_date(); m = rmoney(rnd); t = rtime(rnd); pc = f'{rnd.randint(1, 99)}.{rnd.randint(1, 9)}%'
        T('date', d2, iso2); T('money', m); T('time', t); T('percent', pc)
        B.append(('p', f'Note {i}.{s}: the review took place on {d2} at {t}; the budget was {m} and {pc} was spent.'))
        if o.get('long'):
            for k in range(3): B.append(('p', f'Filler {i}.{s}.{k}: ' + 'text for a long document ' * rnd.randint(8, 14)))
    if o.get('tables', True):
        for tn in range(o.get('ntables', 1)):
            R, C = rnd.randint(3, 5), rnd.randint(3, 4); g = [[f'c{i}t{tn}r{r}c{c}' for c in range(C)] for r in range(R)]; sp = []
            if o.get('merges'):
                sp.append((1, 1, 1, 2)); g[1][2] = ''
                if R > 3: sp.append((2, 0, 3, 0)); g[3][0] = ''
            B.append(('tbl', g, sp))
    for k in range(o.get('images', 0)):
        w, h = rnd.randint(80, 220), rnd.randint(60, 160); B.append(('img', w, h, k))
    for k in range(o.get('links', 0)):
        B.append(('link', f'link text {i}.{k}', f'https://docs.example.org/{i}/{k}/page'))
    if o.get('hebrew'): B.append(('he', rnd.choice(HEB) + f' {i}'))
    if o.get('chart'): B.append(('chart', o['chart']))
    return B, typed, prs
def truth_of(B, typed, prs):
    t = {'typed': typed, 'pairs': prs, 'order': [], 'heads': [], 'buls': [], 'tables': [], 'spans': [], 'images': [], 'links': [], 'chart': [], 'full': []}
    for b in B:
        k = b[0]
        if k == 'h': t['heads'].append((b[1], b[2])); t['order'].append(b[2][:30]); t['full'].append(b[2])
        elif k == 'p': t['order'].append(b[1][:30]); t['full'].append(b[1])
        elif k == 'row': t['order'].append(b[1][:30]); t['full'].append(f'{b[1]} {b[2]} {b[3]}')
        elif k == 'bul': t['buls'].append((b[1], b[2])); t['order'].append(b[1][:30]); t['full'].append(b[1])
        elif k == 'tbl': t['tables'].append(b[1]); t['spans'].append(b[2]); t['full'].append(' '.join(c for r in b[1] for c in r if c))
        elif k == 'img': t['images'].append((b[1], b[2]))
        elif k == 'link': t['links'].append((b[1], b[2])); t['order'].append(b[1][:30]); t['full'].append(b[1])
        elif k == 'he': t['order'].append(b[1][:30]); t['full'].append(b[1])
        elif k == 'contact': t['full'].append(' '.join(b[1]))
    return {k: v for k, v in t.items() if v}
def truth_of_full(t): return list(t.get('full', []))
