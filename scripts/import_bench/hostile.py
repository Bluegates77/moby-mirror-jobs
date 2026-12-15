"""Files that must not crash a tool or hang it. Scored on `survive` only: finished within the limit, process alive. A clean exception counts as surviving."""
import io, os, zipfile
def make_hostile(out, rnd):
    from reportlab.pdfgen import canvas; res = []
    def good_pdf(p, pages=1):
        c = canvas.Canvas(p)
        for k in range(pages): c.drawString(72, 700, f'hostile page {k} 2024-05-06'); c.showPage()
        c.save()
    good_pdf(f'{out}/_g.pdf'); data = open(f'{out}/_g.pdf', 'rb').read(); os.remove(f'{out}/_g.pdf')
    def w(name, b, variant, kind): p = f'{out}/h_{name}'; open(p, 'wb').write(b); res.append((p, variant, kind))
    w('zero.pdf', b'', 'zero-byte', 'pdf'); w('zero.docx', b'', 'zero-byte', 'docx'); w('zero.html', b'', 'zero-byte', 'html'); w('zero.xlsx', b'', 'zero-byte', 'xlsx')
    w('trunc.pdf', data[:len(data) // 2], 'truncated', 'pdf'); w('garbage.pdf', bytes(rnd.getrandbits(8) for _ in range(5000)), 'random-bytes', 'pdf')
    p = f'{out}/_e.pdf'; good_pdf(p)
    try:
        from pypdf import PdfReader, PdfWriter; r = PdfReader(p); wr = PdfWriter(); wr.append(r); wr.encrypt('secret'); b = io.BytesIO(); wr.write(b); w('enc.pdf', b.getvalue(), 'encrypted', 'pdf')
    except Exception: pass
    os.remove(p); p = f'{out}/_m.pdf'; good_pdf(p, 300); w('many.pdf', open(p, 'rb').read(), '300-pages', 'pdf'); os.remove(p)
    z = io.BytesIO()
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('[Content_Types].xml', '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="xml" ContentType="application/xml"/></Types>')
        zf.writestr('word/document.xml', '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>' + '<w:p><w:r><w:t>' + 'A' * 1000 + '</w:t></w:r></w:p>' * 40000 + '</w:body></w:document>')
    w('bomb.docx', z.getvalue(), 'compressed-xml-40MB', 'docx')
    w('deep.html', ('<div>' * 6000 + 'deep 2024-05-06' + '</div>' * 6000).encode(), 'nested-6000', 'html')
    w('wrongext.pdf', _docx_bytes(), 'docx-named-pdf', 'pdf'); w('wrongext.docx', data, 'pdf-named-docx', 'docx')
    w('bigline.csv', (b'a,' * 3000000 + b'z\n'), 'one-6MB-line', 'csv')
    w('nul.html', b'<p>a\x00b</p><script>' + b'x' * 100000 + b'</script>', 'nul-and-big-script', 'html')
    return res
def _docx_bytes():
    import docx; d = docx.Document(); d.add_paragraph('wrong extension 2024-05-06'); b = io.BytesIO(); d.save(b); return b.getvalue()
