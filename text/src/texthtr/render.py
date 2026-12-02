"""Image preparation + ink rendering. black_h64 copied from the baseline (hw.ink.render, no 512 cap)."""
import json, zipfile
import numpy as np, cv2
from PIL import Image

H = 64
MAXW = 1024


def prep_pil_l(g):
    """PIL 'L' image -> float32 [64,w] in [0,1]. Same as baseline DeHTR.prep: BILINEAR, width scaled
    with the aspect ratio and capped at 1024 by squeezing (no 512 cap)."""
    w = min(max(4, round(g.width * H / g.height)), MAXW)
    g = g.resize((w, H), Image.BILINEAR)
    return np.asarray(g, np.float32) / 255.0


def prep_array(g):
    return prep_pil_l(Image.fromarray(np.asarray(g).astype(np.uint8)))


def prep_pil(im):
    """PIL image (any mode, alpha composited on white) -> float32 [64,w]."""
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im); im = bg
    return prep_pil_l(im.convert("L"))


def pad_batch(arrs):
    """list of [64,w] -> tensor-ready np [B,1,64,Wmax] white padded, Wmax multiple of 4; plus widths."""
    W = max(a.shape[1] for a in arrs)
    W = (W + 3) // 4 * 4
    x = np.ones((len(arrs), 1, H, W), np.float32)
    for i, a in enumerate(arrs):
        x[i, 0, :, :a.shape[1]] = a
    return x, [a.shape[1] for a in arrs]


# ---- ink (black_h64) --------------------------------------------------------
def render_strokes(strokes, ink_h=56.0, width=2, margin=4, ink=0):
    """Plain black ink on white, ink height ~56 px in a 64 px image, uncapped width. Returns PIL 'L'... (RGB for parity)."""
    allp = np.concatenate(strokes); lo, hi = allp.min(0), allp.max(0)
    ext = np.maximum(hi - lo, 1.0)
    side = ink_h * ext.max() / ext[1] + 8          # same arithmetic as baseline ink_renders()
    scale = (side - 2 * margin) / ext.max()
    W, Hh = (np.ceil(ext * scale) + 2 * margin).astype(int)
    S = 4
    img = np.full((Hh, W), 255, np.uint8)
    for st in strokes:
        q = np.round(((st - lo) * scale + margin) * (1 << S)).astype(np.int32).reshape(-1, 1, 2)
        if len(q) == 1:
            cv2.circle(img, tuple(int(v) for v in q[0, 0]), max(1, width // 2) << S, int(ink), -1, cv2.LINE_AA, S)
        else:
            cv2.polylines(img, [q], False, int(ink), width, cv2.LINE_AA, S)
    return Image.fromarray(img)


def split_strokes(traj, k=6.0):
    """OnHW trajectories: one (N,2) array, cut at jumps > k x median step."""
    d = np.linalg.norm(np.diff(traj, axis=0), axis=1)
    thr = k * max(np.median(d), 1e-3)
    cuts = np.where(d > thr)[0] + 1
    return [s.astype(np.float32) for s in np.split(traj, cuts) if len(s)]


# ---- .xnote -----------------------------------------------------------------
def _xy(samples):
    return np.asarray([s[:2] for s in samples], np.float64)


def _item_lists(manifest):
    if manifest.get("pages"):
        for i, page in enumerate(manifest["pages"]):
            items = list(page.get("items") or [])
            for room in page.get("rooms") or []:
                items.extend(room.get("items") or [])
            yield i, items
        return
    if manifest.get("items"):
        yield 0, manifest["items"]; return
    for i, room in enumerate(manifest.get("rooms") or []):
        yield i, room.get("items") or []


def strokes_by_page(path):
    m = json.loads(zipfile.ZipFile(path).read("manifest.json"))
    for pi, items in _item_lists(m):
        st = [_xy(it["samples"]) for it in items if it.get("kind") == "stroke" and it.get("samples")]
        if st:
            yield pi, st


def lines_of(strokes, min_gap=40.0):
    """Fixed y-gap line splitter: gap = max(40, 2*median height of substantial (>8) strokes)."""
    boxes = [(float(s[:, 1].min()), float(s[:, 1].max())) for s in strokes]
    heights = [max(b - a, 1.0) for a, b in boxes]
    substantial = [h for h in heights if h > 8]
    pitch = float(np.median(substantial)) if substantial else float(np.median(heights))
    gap = max(min_gap, 2.0 * pitch)
    order = sorted(range(len(strokes)), key=lambda i: (boxes[i][0] + boxes[i][1]) / 2)
    groups, cur, hi = [], [], None
    for i in order:
        c = (boxes[i][0] + boxes[i][1]) / 2
        if cur and c > hi + gap:
            groups.append(cur); cur = []
        if not cur:
            hi = boxes[i][1]
        cur.append(i)
        hi = max(hi, boxes[i][1]) if boxes[i][1] - boxes[i][0] > 0.4 * pitch else max(hi, c)
    if cur:
        groups.append(cur)
    return [[strokes[i] for i in sorted(g)] for g in groups], gap
