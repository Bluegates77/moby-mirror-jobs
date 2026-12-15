"""Adapters. Each takes a path and returns Out. A tool only reports what its own API gives (no help from us beyond flattening its own structures).
Licences are read at run time from the installed package (never typed from memory); `benchmark_only` marks copyleft tools whose code we never copy."""
import io, os, re, shutil, subprocess, importlib.metadata as im
from common import Out, Unsupported
REG = {}
def reg(name, exts, pkg=None, cli=None, benchmark_only=False):
    def d(f): REG[name] = dict(fn=f, exts=set(exts), pkg=pkg, cli=cli, bo=benchmark_only); return f
    return d
def licence(t):
    r = REG[t]
    if r['pkg']:
        try:
            m = im.metadata(r['pkg']); v = m.get('License-Expression') or (m.get('License') or '').split('\n')[0][:60]
            cl = [c.split('::')[-1].strip() for c in (m.get_all('Classifier') or []) if c.startswith('License ::')]
            return (v if v and len(v) < 60 else '') or ', '.join(cl) or 'see package', m.get('Version', '')
        except Exception: return 'not installed', ''
    if r['cli'] == 'pandoc':
        try: o = subprocess.run(['pandoc', '--version'], capture_output=True, text=True).stdout; return ([l for l in o.splitlines() if 'GPL' in l] or ['see pandoc --version'])[0].strip()[:60], o.split()[1]
        except Exception: return 'not installed', ''
    if r['cli'] == 'tesseract':
        try:
            o = subprocess.run(['tesseract', '--version'], capture_output=True, text=True); v = o.stdout.split('\n')[0]
            lic = [l.strip() for l in open('/usr/share/doc/tesseract-ocr/copyright', errors='ignore') if l.lower().startswith('license:')][:1]
            return (lic[0] if lic else 'Apache-2.0 per its copyright file (not found)'), v
        except Exception: return 'not installed', ''
    return '', ''
def plain(md):
    s = re.sub(r'!?\[([^\]]*)\]\(([^)]*)\)', r'\1 \2', md); s = re.sub(r'^\s{0,3}#{1,6}\s*', '', s, flags=re.M); s = re.sub(r'[*_`|]', ' ', s); s = re.sub(r'\\(.)', r'\1', s); s = re.sub(r'^[\s\-:]+$', '', s, flags=re.M)
    return re.sub(r'^\s*[-+] ', '', s, flags=re.M)
def mdlinks(md): return [(a or None, u) for a, u in re.findall(r'(?<!!)\[([^\]]*)\]\(([^)\s]+)', md)]
def O(text, **k): return Out(text=text, **{a: b for a, b in k.items() if b is not None})
# ---------------------------------------------------------------- PDF
@reg('pdfplumber', ['pdf'], 'pdfplumber')
def _pdfplumber(p):
    import pdfplumber; T = []; tb = []; imgs = []; lk = []
    with pdfplumber.open(p) as d:
        for pg in d.pages:
            T.append(pg.extract_text() or '')
            for t in pg.extract_tables(): tb.append([[c or '' for c in r] for r in t])
            imgs += [(int(i['srcsize'][0]), int(i['srcsize'][1])) for i in pg.images if i.get('srcsize')]
            lk += [(None, h['uri']) for h in pg.hyperlinks if h.get('uri')]
    return O('\n'.join(T), tables=tb, images=imgs, links=lk)
@reg('pdfminer.six', ['pdf'], 'pdfminer.six')
def _pdfminer(p):
    from pdfminer.high_level import extract_text; return O(extract_text(p))
@reg('pypdf', ['pdf'], 'pypdf')
def _pypdf(p):
    from pypdf import PdfReader; r = PdfReader(p); T = []; imgs = []; lk = []
    for pg in r.pages:
        T.append(pg.extract_text() or '')
        for a in (pg.get('/Annots') or []):
            a = a.get_object(); act = a.get('/A')
            if act and act.get_object().get('/URI'): lk.append((None, str(act.get_object()['/URI'])))
        try: imgs += [tuple(i.image.size) for i in pg.images]
        except Exception: pass
    return O('\n'.join(T), images=imgs, links=lk)
@reg('pypdfium2', ['pdf'], 'pypdfium2')
def _pdfium(p):
    import pypdfium2 as pdfium; d = pdfium.PdfDocument(p); T = []; imgs = []
    for pg in d:
        T.append(pg.get_textpage().get_text_bounded()); 
        try:
            for o in pg.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE]): imgs.append(tuple(int(x) for x in o.get_size()))
        except Exception: pass
    return O('\n'.join(T), images=imgs)
@reg('pymupdf', ['pdf'], 'PyMuPDF', benchmark_only=True)
def _fitz(p):
    import fitz; d = fitz.open(p); T = []; tb = []; imgs = []; lk = []
    for pg in d:
        T.append(pg.get_text()); lk += [(None, l['uri']) for l in pg.get_links() if l.get('uri')]
        imgs += [(i[2], i[3]) for i in pg.get_images(full=True)]
        try:
            for t in pg.find_tables().tables: tb.append([[c or '' for c in r] for r in t.extract()])
        except Exception: pass
    return O('\n'.join(T), tables=tb, images=imgs, links=lk)
@reg('pymupdf4llm', ['pdf'], 'pymupdf4llm', benchmark_only=True)
def _pm4(p):
    import pymupdf4llm; md = pymupdf4llm.to_markdown(p); return O(plain(md), md=md, links=mdlinks(md))
# ---------------------------------------------------------------- generic converters
def _md_tables(md):
    out = []; cur = []
    for l in md.splitlines():
        if l.strip().startswith('|'):
            if re.fullmatch(r'\|?[\s:\-|]+\|?', l.strip()): continue
            cur.append([c.strip() for c in l.strip().strip('|').split('|')])
        elif cur: out.append(cur); cur = []
    if cur: out.append(cur)
    return out
@reg('markitdown', ['pdf', 'docx', 'pptx', 'xlsx', 'html', 'csv', 'md'], 'markitdown')
def _mid(p):
    from markitdown import MarkItDown; md = MarkItDown().convert(p).text_content; return O(plain(md), md=md, tables=_md_tables(md), links=mdlinks(md))
@reg('docling', ['pdf', 'docx', 'pptx', 'xlsx', 'html', 'csv', 'md', 'png', 'jpg'], 'docling')
def _docling(p):
    from docling.document_converter import DocumentConverter
    global _DL
    try: _DL
    except NameError: _DL = DocumentConverter()
    doc = _DL.convert(p).document; md = doc.export_to_markdown(); tb = []
    for t in doc.tables:
        try: tb.append([[c.text for c in r] for r in t.data.grid])
        except Exception: pass
    imgs = []
    for pic in doc.pictures:
        try: im_ = pic.get_image(doc); imgs.append(tuple(im_.size))
        except Exception: pass
    return O(plain(md), md=md, tables=tb, images=imgs, links=mdlinks(md))
@reg('unstructured', ['pdf', 'docx', 'pptx', 'xlsx', 'html', 'csv', 'md', 'png', 'jpg'], 'unstructured')
def _uns(p):
    from unstructured.partition.auto import partition
    kw = {'strategy': 'fast'} if p.lower().endswith('.pdf') else {}; els = partition(filename=p, **kw)
    return O('\n'.join(e.text for e in els if e.text))
@reg('pandoc', ['docx', 'pptx', 'html', 'md', 'xlsx'], cli='pandoc', benchmark_only=True)
def _pandoc(p):
    if p.lower().endswith(('.xlsx', '.pptx')): raise Unsupported('this pandoc has no reader for that format')
    md = subprocess.run(['pandoc', p, '-t', 'gfm', '--wrap=none'], capture_output=True, text=True, timeout=120).stdout
    if not md.strip(): raise RuntimeError('empty')
    return O(plain(md), md=md, tables=_md_tables(md), links=mdlinks(md))
# ---------------------------------------------------------------- Office
@reg('python-docx', ['docx'], 'python-docx')
def _pydocx(p):
    import docx; d = docx.Document(p); T = []; md = []; tb = []
    for para in d.paragraphs:
        t = para.text; s = para.style.name or ''
        if not t.strip(): continue
        T.append(t)
        if s.startswith('Heading'): md.append('#' * int(re.sub(r'\D', '', s) or 1) + ' ' + t)
        elif s.startswith('List Bullet'): md.append('  ' * (int(re.sub(r'\D', '', s) or 1) - 1) + '- ' + t)
        else: md.append(t)
    for t in d.tables:
        g = [[c.text for c in r.cells] for r in t.rows]; tb.append(g); T += [' '.join(r) for r in g]
    imgs = []
    for r in d.part.rels.values():
        if 'image' in r.reltype:
            try:
                from PIL import Image; imgs.append(Image.open(io.BytesIO(r.target_part.blob)).size)
            except Exception: pass
    lk = [(None, r.target_ref) for r in d.part.rels.values() if r.reltype.endswith('/hyperlink')]
    return O('\n'.join(T), md='\n'.join(md), tables=tb, images=imgs, links=lk)
@reg('mammoth', ['docx'], 'mammoth')
def _mammoth(p):
    import mammoth
    with open(p, 'rb') as f: r = mammoth.convert_to_markdown(f)
    md = r.value; return O(plain(md), md=md, tables=_md_tables(md), links=mdlinks(md))
@reg('python-pptx', ['pptx'], 'python-pptx')
def _pypptx(p):
    from pptx import Presentation; from pptx.util import Pt; pr = Presentation(p); T = []; md = []; tb = []; imgs = []; lk = []
    def walk(shapes):
        for sh in shapes:
            if sh.shape_type == 6: walk(sh.shapes); continue
            if getattr(sh, 'has_text_frame', False) and sh.has_text_frame:
                for para in sh.text_frame.paragraphs:
                    t = ''.join(r.text for r in para.runs)
                    for r in para.runs:
                        if r.hyperlink and r.hyperlink.address: lk.append((r.text, r.hyperlink.address))
                    if t.strip():
                        T.append(t); pPr = para._p.pPr; bu = pPr is not None and pPr.find('{http://schemas.openxmlformats.org/drawingml/2006/main}buChar') is not None
                        md.append(('  ' * para.level + '- ' + t) if bu else (('# ' + t) if sh.is_placeholder and 'TITLE' in str(sh.placeholder_format.type) else t))
            if getattr(sh, 'has_table', False) and sh.has_table:
                g = [[c.text for c in r.cells] for r in sh.table.rows]; tb.append(g); T.extend(' '.join(r) for r in g)
            if sh.shape_type == 13:
                try:
                    from PIL import Image; imgs.append(Image.open(io.BytesIO(sh.image.blob)).size)
                except Exception: pass
    for s in pr.slides: walk(s.shapes)
    return O('\n'.join(T), md='\n'.join(md), tables=tb, images=imgs, links=lk)
@reg('openpyxl', ['xlsx'], 'openpyxl')
def _openpyxl(p):
    import openpyxl; wb = openpyxl.load_workbook(p, data_only=True); tb = []; T = []; imgs = []; lk = []
    for ws in wb:
        g = []
        for r in ws.iter_rows():
            row = []
            for c in r:
                v = c.value
                if v is None: row.append('')
                elif hasattr(v, 'strftime'):
                    row.append(v.isoformat(sep=' ') if hasattr(v, 'hour') else v.isoformat())   # a typed cell as the library gives it (a datetime), flattened by its own isoformat
                else: row.append(str(v))
                if c.hyperlink and c.hyperlink.target: lk.append((str(v), c.hyperlink.target))
            g.append(row)
        tb.append(g); T += [' '.join(r) for r in g]
        try:
            from PIL import Image; imgs += [Image.open(io.BytesIO(i._data())).size for i in ws._images]
        except Exception: pass
    return O('\n'.join(T), tables=tb, images=imgs, links=lk)
@reg('pandas', ['xlsx', 'csv'], 'pandas')
def _pandas(p):
    import pandas as pd
    if p.endswith('.csv'): df = pd.read_csv(p, sep=None, engine='python', header=None, dtype=str, keep_default_na=False, encoding_errors='replace'); dfs = [df]
    else: dfs = list(pd.read_excel(p, sheet_name=None, header=None).values())
    g = [[('' if (x != x) else str(x)) for x in r] for df in dfs for r in df.values.tolist()]
    return O('\n'.join(' '.join(r) for r in g), tables=[g])
@reg('csv-stdlib', ['csv'], None)
def _csv(p):
    import csv; raw = open(p, 'rb').read()
    txt = raw.decode('utf-8-sig', errors='replace'); dia = csv.Sniffer().sniff(txt[:4096], delimiters=',;\t'); g = list(csv.reader(io.StringIO(txt, newline=''), dia))
    return O('\n'.join(' '.join(r) for r in g), tables=[g])
# ---------------------------------------------------------------- HTML / Markdown
@reg('beautifulsoup4', ['html'], 'beautifulsoup4')
def _bs4(p):
    from bs4 import BeautifulSoup; s = BeautifulSoup(open(p, 'rb').read(), 'lxml'); tb = []; imgs = []
    for t in s.find_all('table'): tb.append([[c.get_text(' ', strip=True) for c in r.find_all(['td', 'th'])] for r in t.find_all('tr')])
    for i in s.find_all('img'):
        try: imgs.append((int(i.get('width')), int(i.get('height'))))
        except Exception: pass
    return O(s.get_text(' '), tables=tb, images=imgs, links=[(a.get_text(strip=True), a['href']) for a in s.find_all('a', href=True)])   # plain get_text: includes script/style/comment text
@reg('beautifulsoup4+clean', ['html'], 'beautifulsoup4')
def _bs4c(p):
    from bs4 import BeautifulSoup, Comment; s = BeautifulSoup(open(p, 'rb').read(), 'lxml')
    for t in s(['script', 'style']): t.decompose()
    for c in s.find_all(string=lambda x: isinstance(x, Comment)): c.extract()
    return O(s.get_text(' '))
@reg('markdownify', ['html'], 'markdownify')
def _mdify(p):
    from markdownify import markdownify as m; md = m(open(p, encoding='utf-8', errors='replace').read(), heading_style='ATX'); return O(plain(md), md=md, tables=_md_tables(md), links=mdlinks(md))
@reg('trafilatura', ['html'], 'trafilatura')
def _traf(p):
    import trafilatura; md = trafilatura.extract(open(p, encoding='utf-8', errors='replace').read(), output_format='markdown', include_tables=True, include_links=True, include_images=True, favor_recall=True) or ''
    if not md: raise RuntimeError('nothing extracted')
    return O(plain(md), md=md, tables=_md_tables(md), links=mdlinks(md))
@reg('markdown-it-py', ['md'], 'markdown-it-py')
def _mdit(p):
    from markdown_it import MarkdownIt; src = open(p, encoding='utf-8', errors='replace').read(); toks = MarkdownIt('gfm-like').parse(src) if False else MarkdownIt('commonmark').enable('table').parse(src)
    T = [t.content for t in toks if t.type == 'inline']; lk = []
    for t in toks:
        for c in (t.children or []):
            if c.type == 'link_open': lk.append((None, c.attrGet('href')))
    return O('\n'.join(T), md=src, tables=_md_tables(src), links=mdlinks(src) or lk)
# ---------------------------------------------------------------- OCR (images, and PDFs rendered to images)
def _page_images(p, maxp=3, dpi=200):
    if p.lower().endswith('.pdf'):
        import pypdfium2 as pdfium; d = pdfium.PdfDocument(p); return [d[i].render(scale=dpi / 72).to_pil().convert('RGB') for i in range(min(len(d), maxp))]
    from PIL import Image; return [Image.open(p).convert('RGB')]
@reg('tesseract', ['pdf', 'png', 'jpg'], cli='tesseract')
def _tess(p):
    import pytesseract; return O('\n'.join(pytesseract.image_to_string(i) for i in _page_images(p)))
@reg('rapidocr', ['pdf', 'png', 'jpg'], 'rapidocr-onnxruntime')
def _rapid(p):
    import numpy as np; from rapidocr_onnxruntime import RapidOCR
    global _RO
    try: _RO
    except NameError: _RO = RapidOCR()
    T = []
    for i in _page_images(p):
        r, _ = _RO(np.asarray(i)); T += [x[1] for x in (r or [])]
    return O('\n'.join(T))
@reg('easyocr', ['pdf', 'png', 'jpg'], 'easyocr')
def _easy(p):
    import numpy as np, easyocr
    global _EO
    try: _EO
    except NameError: _EO = easyocr.Reader(['en'], gpu=False, verbose=False)
    T = []
    for i in _page_images(p): T += _EO.readtext(np.asarray(i), detail=0)
    return O('\n'.join(T))
def run(name, path): return REG[name]['fn'](path)
def available(name):
    r = REG[name]
    try:
        if r['cli'] and not shutil.which(r['cli']): return False
        if r['pkg']: im.version(r['pkg'])
        return True
    except Exception: return False
