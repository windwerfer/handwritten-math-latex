"""Eval sets (ScaDS test/val, OnHW black_h64 400 words, Thomas 9 lines) + batch-1 inference + scores table."""
import json, pickle, random
from pathlib import Path
import numpy as np, torch
from PIL import Image
from .render import prep_pil, prep_pil_l, pad_batch, render_strokes, split_strokes, strokes_by_page, lines_of
from .ctc import greedy_decode, score

AO = [chr(65 + i) for i in range(26)] + [chr(97 + i) for i in range(26)] + list("ÄÖÜäöüß")

BASELINE = {  # zero-shot de-htr-web-v2 fp32, from text-htr-baseline/results
    "scads_test": dict(cer=0.0825, wer=0.332),
    "onhw_black_h64": dict(cer=0.1267, wer=0.608, exact=0.393),
    "thomas_black_h64": dict(cer=0.1143, wer=0.462, exact=1 / 9, umlaut="23/25"),
}


@torch.no_grad()
def predict(model, arrs, alphabet, device, bs=1):
    """Batch-1 (default) inference identical to the on-device protocol; returns list of strings."""
    model.eval(); out = []
    order = sorted(range(len(arrs)), key=lambda i: arrs[i].shape[1])
    res = {}
    for s in range(0, len(order), bs):
        ids = order[s:s + bs]
        x, _ = pad_batch([arrs[i] for i in ids])
        lg = model(torch.from_numpy(x).to(device)).float().cpu().numpy()
        for k, i in enumerate(ids):
            T = (arrs[i].shape[1] + 3) // 4
            res[i] = greedy_decode(lg[k][:T], alphabet)
    return [res[i] for i in range(len(arrs))]


def scads_set(root, split, limit=None):
    man = json.load(open(Path(root) / "data/split_manifest_v1.json"))
    rows = man["lines"][split][:limit]
    return [r["id"] for r in rows], [r["text"] for r in rows], \
        [prep_pil(Image.open(Path(root) / "data/scads/images/lines" / Path(r["image"]).name)) for r in rows]


def onhw_set(root, per=200, seed=0, replay_baseline_rng=True):
    """Same 400 words as the baseline run. The baseline shared one Random(0) that had already shuffled the fhswf_7
    shard (1356 rows) and DHSD test (1194 rows); we replay those two shuffles so the same words are drawn."""
    rnd = random.Random(seed)
    if replay_baseline_rng:
        rnd.shuffle(list(range(1356))); rnd.shuffle(list(range(1194)))
    ids, refs, arrs = [], [], []
    for p, suf in ((1, "f"), (2, "l")):
        d = Path(root) / f"data/onhw/OnHW-wordsTraj_person{p}/0"
        g = pickle.load(open(d / f"all_val_gt_{suf}.pkl", "rb"))
        t = pickle.load(open(d / f"all_val_gt_traj_{suf}.pkl", "rb"))
        idx = [i for i, x in enumerate(g) if 59 in list(x)]
        rnd.shuffle(idx)
        for i in idx[:per]:
            st = split_strokes(np.asarray(t[i], np.float64))
            ids.append(f"p{p}_{i}"); refs.append("".join(AO[c] for c in g[i] if c < 59))
            arrs.append(prep_pil_l(render_strokes(st)))
    return ids, refs, arrs


def thomas_set(root):
    root = Path(root)
    refs = [l.strip() for l in open(root / "eval/sentences_de.txt", encoding="utf-8") if l.strip()]
    lines = []
    for _, st in strokes_by_page(root / "eval/thomas.xnote"):
        ln, _ = lines_of(st); lines.extend(ln)
    n = min(len(lines), len(refs))
    return [f"thomas_{i}" for i in range(n)], refs[:n], [prep_pil_l(render_strokes(l)) for l in lines[:n]], len(lines), len(refs)


def run_set(model, name, ids, refs, arrs, alphabet, device):
    hyps = predict(model, arrs, alphabet, device)
    sc = score(list(zip(refs, hyps)))
    preds = [dict(set=name, id=i, ref=r, hyp=h) for i, r, h in zip(ids, refs, hyps)]
    return sc, preds


def full_eval(model, root, alphabet, device, scads_limit=None, log=print):
    root = Path(root)
    sets = {}
    sets["scads_test"] = scads_set(root, "test", scads_limit)
    if (root / "data/onhw").exists():
        sets["onhw_black_h64"] = onhw_set(root)
    else:
        log("skip OnHW eval (not present); score later on the box from the exported weights")
    if (root / "eval/thomas.xnote").exists() and (root / "eval/sentences_de.txt").exists():
        t = thomas_set(root)
        sets["thomas_black_h64"] = t[:3]
        if t[3] != t[4]:
            log(f"WARNING thomas: {t[3]} ink lines vs {t[4]} refs")
    else:
        log("skip Thomas eval (not present); score later on the box from the exported weights")
    results, preds = {}, []
    for name, (ids, refs, arrs) in sets.items():
        sc, p = run_set(model, name, ids, refs, arrs, alphabet, device)
        results[name] = sc; preds += p
    return results, preds


def table(results):
    lines = [f"{'setup':20s} {'n':>5s} {'CER':>7s} {'WER':>7s} {'exact':>7s} {'umlaut+ß':>9s} | baseline CER / WER",
             "-" * 86]
    for k, r in results.items():
        b = BASELINE.get(k, {})
        bs = f"{100*b['cer']:.2f}% / {100*b['wer']:.1f}%" if b else ""
        d = f"  (Δ CER {100*(r['cer']-b['cer']):+.2f} pt)" if b else ""
        lines.append(f"{k:20s} {r['n']:5d} {100*r['cer']:6.2f}% {100*r['wer']:6.1f}% {100*r['exact']:6.1f}% "
                     f"{r['umlaut_hit']:>4d}/{r['umlaut_tot']:<4d} | {bs}{d}")
    return "\n".join(lines)
