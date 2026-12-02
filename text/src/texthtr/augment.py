"""Light/medium augmentation on float32 [64,w] images (white=1). Keeps ink height; umlaut dots are not erased."""
import numpy as np, cv2

H = 64


def _affine(a, M, out_w, border=1.0):
    return cv2.warpAffine(a, M, (out_w, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=float(border))


def augment(a, rng, strength=1.0, maxw=1024):
    """strength 1.0 = full (synthetic), ~0.5 = light (real)."""
    s = strength
    w = a.shape[1]
    # width jitter (horizontal stretch)
    if rng.random() < 0.7:
        f = float(np.exp(rng.normal(0, 0.12 * s)))
        f = float(np.clip(f, 0.75, 1.3))
        w2 = max(8, int(round(w * f)))
        a = cv2.resize(a, (w2, H), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
        w = w2
    # slant (shear) + small rotation + vertical shift, around image centre
    if rng.random() < 0.8:
        sh = float(np.clip(rng.normal(0, 0.15 * s), -0.35, 0.35))          # tan(slant)
        rot = float(np.deg2rad(np.clip(rng.normal(0, 1.2 * s), -3, 3)))
        ty = float(rng.uniform(-2, 2) * s)
        pad = int(np.ceil(abs(sh) * H / 2)) + 4
        M = np.array([[np.cos(rot), -np.sin(rot) + sh, 0], [np.sin(rot), np.cos(rot), 0]], np.float64)
        c = np.array([w / 2 + pad, H / 2])
        M[:, 2] = c - M[:, :2] @ np.array([w / 2, H / 2]) + [0, ty]
        a = _affine(a, M, w + 2 * pad)
        w = a.shape[1]
    # random side padding (translation)
    l, r = int(rng.integers(0, 10)), int(rng.integers(0, 10))
    if l or r:
        a = np.concatenate([np.ones((H, l), np.float32), a, np.ones((H, r), np.float32)], 1)
    # stroke thickness: occasional 3x3 min-filter (thicker) -- dots stay visible (only grows ink)
    if rng.random() < 0.15 * s:
        a = cv2.erode(a, np.ones((2, 2), np.uint8))
    # blur / contrast / gamma / noise
    if rng.random() < 0.3 * s:
        a = cv2.GaussianBlur(a, (0, 0), float(rng.uniform(0.3, 0.9)))
    if rng.random() < 0.5 * s:
        k = float(rng.uniform(0.55, 1.0)); a = 1.0 - (1.0 - a) * k          # lower ink contrast
    if rng.random() < 0.3 * s:
        a = np.power(np.clip(a, 0, 1), float(rng.uniform(0.7, 1.4)))
    if rng.random() < 0.2 * s:
        a = a + rng.normal(0, 0.02, a.shape).astype(np.float32)
    a = np.clip(a, 0, 1).astype(np.float32)
    if a.shape[1] > maxw:                                                   # cap by squeezing, never crop
        a = cv2.resize(a, (maxw, H), interpolation=cv2.INTER_AREA)
    return a
