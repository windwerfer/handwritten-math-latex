"""Smoke: PyTorch (loaded from ONNX) vs onnxruntime on ScaDS test lines."""
import json, sys
from pathlib import Path
import numpy as np, torch, onnxruntime as ort
from PIL import Image
from .model import DeHTR2, load_alphabet, n_params
from .load_onnx_weights import load_onnx_weights
from .render import prep_pil, pad_batch
from .ctc import greedy_decode, score


def run(root, n=12, threads=4):
    root = Path(root)
    onnx_p = root / "models-ref/dehtr2_model-fp32.onnx"
    alpha = load_alphabet(root / "models-ref/dehtr2_config.json")
    model = load_onnx_weights(DeHTR2(len(alpha) + 1), onnx_p).eval()
    print(f"params: {n_params(model):,}")
    man = json.load(open(root / "data/split_manifest_v1.json"))
    rows = man["lines"]["test"]
    rng = np.random.default_rng(0)
    rows = [rows[i] for i in sorted(rng.choice(len(rows), n, replace=False))]
    so = ort.SessionOptions(); so.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(onnx_p), so, providers=["CPUExecutionProvider"])
    torch.set_num_threads(threads)
    pt_pairs, ox_pairs, mism, maxdiff = [], [], 0, 0.0
    for r in rows:
        a = prep_pil(Image.open(root / "data/scads/images/lines" / Path(r["image"]).name))
        x, _ = pad_batch([a])
        lo = sess.run(None, {"image": x})[0][0]
        with torch.no_grad():
            lp = model(torch.from_numpy(x))[0].numpy()
        maxdiff = max(maxdiff, float(np.abs(lo - lp).max()))
        hp, ho = greedy_decode(lp, alpha), greedy_decode(lo, alpha)
        mism += hp != ho
        pt_pairs.append((r["text"], hp)); ox_pairs.append((r["text"], ho))
    sp, so_ = score(pt_pairs), score(ox_pairs)
    print(f"onnx CER {sp and so_['cer']:.4f}  torch CER {sp['cer']:.4f}  decode mismatches {mism}/{len(rows)}  max|logit diff| {maxdiff:.2e}")
    assert mism <= 1, f"{mism} decode mismatches: ONNX weight load is wrong"
    assert 0.0 <= sp["cer"] <= 0.20, f"torch CER {sp['cer']:.3f} outside plausible band"
    print("SMOKE OK (weight load)")
    return model, sp, so_, mism, maxdiff


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else ".", int(sys.argv[2]) if len(sys.argv) > 2 else 12)
