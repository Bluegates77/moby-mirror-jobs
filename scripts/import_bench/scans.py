"""Scans and photos made from a digital page (same truth). Each degradation is deterministic given rnd."""
import io, os, random
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance, ImageDraw
VARIANTS = ['clean-300dpi', 'low-res-100dpi', 'rotated-2deg', 'rotated-5deg', 'blur', 'noise', 'low-contrast', 'shadow-gradient', 'jpeg-q18', 'salt-pepper', 'photo-on-desk', 'image-only-pdf', 'skew-and-noise']
def render(pdf_path, dpi):
    import pypdfium2 as pdfium
    d = pdfium.PdfDocument(pdf_path); im = d[0].render(scale=dpi / 72).to_pil().convert('RGB'); d.close(); return im
def noise(im, s, rnd):
    a = np.asarray(im).astype('float32'); g = np.random.RandomState(rnd.randint(0, 2**31 - 1)).normal(0, s, a.shape); return Image.fromarray(np.clip(a + g, 0, 255).astype('uint8'))
def degrade(im, v, rnd):
    if v == 'rotated-2deg': return im.rotate(rnd.choice([-2, 2]), expand=True, fillcolor='white', resample=Image.BICUBIC)
    if v == 'rotated-5deg': return im.rotate(rnd.choice([-5, 5]), expand=True, fillcolor='white', resample=Image.BICUBIC)
    if v == 'blur': return im.filter(ImageFilter.GaussianBlur(1.6))
    if v == 'noise': return noise(im, 28, rnd)
    if v == 'low-contrast': return ImageEnhance.Contrast(im).enhance(.35)
    if v == 'shadow-gradient':
        a = np.asarray(im).astype('float32'); h, w = a.shape[:2]; g = np.linspace(.45, 1, w)[None, :, None]; return Image.fromarray((a * g).astype('uint8'))
    if v == 'salt-pepper':
        a = np.array(im); r = np.random.RandomState(rnd.randint(0, 2**31 - 1)); m = r.rand(*a.shape[:2]); a[m < .01] = 0; a[m > .99] = 255; return Image.fromarray(a)
    if v == 'photo-on-desk':
        w, h = im.size; bg = Image.new('RGB', (int(w * 1.3), int(h * 1.2)), (90, 70, 55)); bg = noise(bg, 12, rnd)
        r = im.rotate(rnd.choice([-4, 3]), expand=True, fillcolor=(90, 70, 55)); bg.paste(r, (int(w * .12), int(h * .08))); return ImageEnhance.Brightness(bg).enhance(.85)
    if v == 'skew-and-noise':
        w, h = im.size; im = im.transform((w, h), Image.AFFINE, (1, .04, 0, 0, 1, 0), fillcolor='white', resample=Image.BICUBIC); return noise(im.rotate(1.5, fillcolor='white'), 18, rnd)
    return im
def make_scans(out, srcs, n, rnd):
    res = []
    for k in range(n):
        s = srcs[k % len(srcs)]; v = VARIANTS[k % len(VARIANTS)]; dpi = {'low-res-100dpi': 100}.get(v, 200)
        im = degrade(render(os.path.join(out, s['file']), dpi), v, rnd); base = os.path.join(out, f's{k:05d}')
        if v == 'jpeg-q18': fn = base + '.jpg'; im.save(fn, quality=18)
        elif v == 'image-only-pdf': fn = base + '.pdf'; im.save(fn, 'PDF', resolution=dpi)
        else: fn = base + '.png'; im.save(fn)
        res.append((fn, v, fn.rsplit('.', 1)[1]))
    return res
