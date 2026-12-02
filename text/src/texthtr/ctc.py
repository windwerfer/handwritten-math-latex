"""Greedy CTC decode + metrics (blank=0, alphabet index = class-1)."""
import re, unicodedata
import numpy as np


def greedy_ids(logits):
    """logits [T,C] -> list of class ids after collapse+blank removal."""
    ids = np.asarray(logits).argmax(-1)
    out, prev = [], 0
    for i in ids:
        if i != 0 and i != prev:
            out.append(int(i))
        prev = i
    return out


def greedy_decode(logits, alphabet):
    return "".join(alphabet[i - 1] for i in greedy_ids(logits))


def norm(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip()


def lev(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


UMLAUT = set("äöüÄÖÜß")


def score(pairs):
    ce = cn = we = wn = ex = uh = ut = 0
    for r, h in pairs:
        r, h = norm(r), norm(h)
        ce += lev(r, h); cn += len(r)
        we += lev(r.split(), h.split()); wn += len(r.split())
        ex += r == h
        for c in UMLAUT:
            n = r.count(c); ut += n; uh += min(n, h.count(c))
    return dict(n=len(pairs), cer=ce / max(cn, 1), wer=we / max(wn, 1), exact=ex / max(len(pairs), 1),
                umlaut_hit=uh, umlaut_tot=ut)
