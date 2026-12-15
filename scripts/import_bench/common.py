"""Shared helpers. norm() is applied to BOTH the truth and a tool's output before any comparison."""
import unicodedata, re
_ZW = dict.fromkeys(map(ord, '​‌‍‎‏⁠﻿­'), None)
def norm(s):
    s = unicodedata.normalize('NFKC', s or '').translate(_ZW)
    s = re.sub(r'[‐-―−]', '-', s)
    s = s.replace('‘', "'").replace('’', "'").replace('“', '"').replace('”', '"')
    return re.sub(r'\s+', ' ', s).strip()
def nospace(s): return norm(s).replace(' ', '')
class Out(dict):
    """What a tool returns. text: str (required). Optional: md (str with # headings and - bullets), tables (list of grids, grid = list of rows of str),
    images (list of (w,h)), links (list of (anchor_or_None, url)). A missing optional field means: this tool does not give that."""
class Unsupported(Exception): pass
