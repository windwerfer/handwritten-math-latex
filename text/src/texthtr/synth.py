"""Synthetic line images. (a) font: OFL handwriting fonts rendered as text. (b) stroke: the same glyphs reduced to
1-px skeletons (Zhang-Suen), elastically warped and re-drawn as a variable-width pen line, i.e. stylus-like black ink.
Umlaut dots survive thinning as points and are re-inflated by the pen width."""
import numpy as np, cv2
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

H = 64


def list_fonts(font_dir):
    return sorted(str(p) for p in Path(font_dir).glob("*.ttf"))


class FontCache:
    def __init__(self, paths):
        self.paths = paths; self.cache = {}

    def get(self, path, size, wght=None):
        k = (path, size, wght)
        if k not in self.cache:
            if len(self.cache) > 200:
                self.cache.clear()
            f = ImageFont.truetype(path, size)
            if wght is not None:
                try:
                    f.set_variation_by_axes([wght])
                except Exception:
                    pass
            self.cache[k] = f
        return self.cache[k]


def render_text_gray(text, font, pad=6):
    """Dark text on white, tight-ish crop with padding. returns uint8 array or None."""
    l, t, r, b = font.getbbox(text)
    asc, desc = font.getmetrics()
    w, h = r - min(l, 0) + 2 * pad, asc + desc + 2 * pad
    img = Image.new("L", (max(w, 8), max(h, 8)), 255)
    ImageDraw.Draw(img).text((pad - min(l, 0), pad), text, fill=0, font=font)
    a = np.asarray(img)
    ys, xs = np.where(a < 160)
    if len(ys) < 5:
        return None
    return a[max(ys.min() - 2, 0):ys.max() + 3, max(xs.min() - 4, 0):xs.max() + 5]


def font_line(text, fonts, rng, fc, ink_h=None):
    path = fonts[int(rng.integers(len(fonts)))]
    size = int(rng.integers(60, 110))
    wght = int(rng.integers(400, 700)) if "[" in path else None
    a = render_text_gray(text, fc.get(path, size, wght))
    if a is None:
        return None
    ink = float(rng.uniform(0, 70)) / 255
    h, w = a.shape
    # fit: ink bbox height -> ~56 px (like real ink lines) with some variation; width keeps aspect
    th = float(rng.uniform(48, 62))
    # tall/short strings (e.g. no ascender) are scaled by their *line* box, so use the crop height directly
    nw = int(max(8, round(w * th / h)))
    im = cv2.resize(a.astype(np.float32) / 255, (nw, int(round(th))), interpolation=cv2.INTER_AREA)
    im = 1.0 - (1.0 - im) * (1.0 - ink)
    out = np.ones((H, nw), np.float32)
    y0 = int(rng.integers(0, H - im.shape[0] + 1))
    out[y0:y0 + im.shape[0]] = im
    return out


def zhang_suen(b):
    """b: bool image. Returns thinned bool image (vectorised)."""
    b = np.pad(b, 1).astype(np.uint8)
    while True:
        changed = False
        for step in (0, 1):
            P2, P3, P4, P5 = b[:-2, 1:-1], b[:-2, 2:], b[1:-1, 2:], b[2:, 2:]
            P6, P7, P8, P9 = b[2:, 1:-1], b[2:, :-2], b[1:-1, :-2], b[:-2, :-2]
            c = b[1:-1, 1:-1]
            nb = P2 + P3 + P4 + P5 + P6 + P7 + P8 + P9
            seq = [P2, P3, P4, P5, P6, P7, P8, P9, P2]
            A = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8) for i in range(8))
            if step == 0:
                m = (P2 * P4 * P6 == 0) & (P4 * P6 * P8 == 0)
            else:
                m = (P2 * P4 * P8 == 0) & (P2 * P6 * P8 == 0)
            rm = (c == 1) & (nb >= 2) & (nb <= 6) & (A == 1) & m
            if rm.any():
                b[1:-1, 1:-1][rm] = 0; changed = True
        if not changed:
            break
    return b[1:-1, 1:-1].astype(bool)


def _smooth_noise(shape, scale, amp, rng):
    h, w = shape
    small = rng.normal(0, 1, (max(2, h // scale + 2), max(2, w // scale + 2))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC) * amp


def stroke_line(text, fonts, rng, fc):
    path = fonts[int(rng.integers(len(fonts)))]
    size = int(rng.integers(50, 80))
    wght = int(rng.integers(300, 500)) if "[" in path else None
    a = render_text_gray(text, fc.get(path, size, wght))
    if a is None:
        return None
    S = 2                                                   # work at 2x final scale
    th = 56 * S * float(rng.uniform(0.85, 1.05))
    h, w = a.shape
    nw = int(max(16, round(w * th / h)))
    if nw > 2400 * S / 2 * 1.0 and nw > 1024 * S * 1.5:
        return None
    g = cv2.resize(a, (nw, int(round(th))), interpolation=cv2.INTER_AREA)
    sk = zhang_suen(g < 140).astype(np.float32)
    # elastic warp + baseline wobble (strokes remain 1-px lines, kept connected by bilinear + threshold)
    hh, ww = sk.shape
    dx = _smooth_noise((hh, ww), 24, float(rng.uniform(0.5, 2.0)) * S, rng)
    dy = _smooth_noise((hh, ww), 40, float(rng.uniform(0.5, 2.0)) * S, rng) \
        + (np.sin(np.arange(ww) / float(rng.uniform(80, 250)) * S + rng.uniform(0, 6.28)) * rng.uniform(0, 2.5) * S)[None, :]
    xs, ys = np.meshgrid(np.arange(ww, dtype=np.float32), np.arange(hh, dtype=np.float32))
    sk = cv2.remap(cv2.dilate(sk, np.ones((2, 2), np.uint8)), (xs + dx).astype(np.float32), (ys + dy).astype(np.float32), cv2.INTER_LINEAR, borderValue=0)
    sk = (sk > 0.25).astype(np.uint8) * 255
    # pen: width (final px) 1.6-3.6, optionally varying along x via two blended thicknesses
    wpx = float(rng.uniform(1.6, 3.6)) * S
    k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(2, int(round(wpx))),) * 2)
    ink = cv2.dilate(sk, k1)
    if rng.random() < 0.5:
        k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(2, int(round(wpx * 1.5))),) * 2)
        ramp = np.clip(_smooth_noise((1, ww), 120, 1.0, rng) + 0.5, 0, 1)
        ink = np.where(ramp > 0.5, cv2.dilate(sk, k2), ink).astype(np.uint8)
    ink = ink.astype(np.float32) / 255
    nh = int(round(th / S)); nw2 = max(8, int(round(ww / S)))
    im = cv2.resize(ink, (nw2, nh), interpolation=cv2.INTER_AREA)
    col = float(rng.uniform(0, 0.25))
    im = 1.0 - im * (1.0 - col)
    out = np.ones((H, nw2), np.float32)
    ph = min(nh, H); y0 = int(rng.integers(0, H - ph + 1))
    out[y0:y0 + ph] = im[:ph]
    return out
