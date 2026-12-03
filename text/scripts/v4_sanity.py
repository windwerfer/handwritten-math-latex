"""CPU sanity: a few steps at the v4 LR should not raise CTC val loss on a small ScaDS slice."""
import json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F

ROOT = Path("/workspace/text-htr-train")
sys.path.insert(0, str(ROOT / "src"))

from texthtr.model import DeHTR2, load_alphabet
from texthtr.load_onnx_weights import load_onnx_weights
from texthtr import data as D
from texthtr.train import (make_optimizer, set_encoder_trainable, val_ctc_loss, val_full, loader)

STEPS = 12
BS = 8
LR = 1e-5
ENC_MULT = 0.1
VAL_N = 48
TRAIN_N = 128
SEED = 0
OUT = ROOT / "runs/v4/sanity.json"


def main():
    t0 = time.time()
    cfg = ROOT / "models-ref/dehtr2_config.json"
    alphabet = load_alphabet(cfg); A = set(alphabet)
    dev = "cpu"
    torch.manual_seed(SEED); np.random.seed(SEED)
    print("loading weights + ScaDS...", flush=True)
    base = load_onnx_weights(DeHTR2(len(alphabet) + 1), ROOT / "models-ref/dehtr2_model-fp32.onnx").to(dev)
    scads = D.load_scads(ROOT, "train", A, TRAIN_N)
    val = D.load_scads(ROOT, "val", A, None)
    print(f"scads_train {len(scads)} val {len(val)} (scoring {VAL_N})", flush=True)
    # ScaDS-only mix, no synth, so the LR itself is what we test
    ds = D.MixDataset(scads, D.Real("fhswf"), D.Real("dhsd"), texts=[], fonts=[],
                      epoch_size=max(STEPS * BS, BS), seed=SEED,
                      props=dict(scads=1.0, fhswf=0, dhsd=0, font=0, stroke=0))
    ds.epoch = 1
    set_encoder_trainable(base, False)
    opt = make_optimizer(base, LR, 1e-4, ENC_MULT)
    loss0 = val_ctc_loss(base, val, alphabet, dev, n=VAL_N)
    cer0 = val_full(base, type("V", (), {"imgs": [val.imgs[i] for i in np.linspace(0, len(val)-1, VAL_N).astype(int)],
                                         "texts": [val.texts[i] for i in np.linspace(0, len(val)-1, VAL_N).astype(int)]})(),
                    alphabet, dev)["cer"]
    print(f"init  val_ctc_loss {loss0:.4f}  subset CER {100*cer0:.2f}%  lr {LR:.2e} encoder frozen", flush=True)

    base.train()
    step = 0
    run = []
    for b in loader(ds, BS, 0, alphabet):
        if step >= STEPS:
            break
        x = b["x"].to(dev)
        lg = base(x, b["frames"].to(dev))
        lp = F.log_softmax(lg.float(), -1).transpose(0, 1)
        loss = F.ctc_loss(lp, b["targets"].to(dev), b["frames"], b["t_len"], blank=0, reduction="mean", zero_infinity=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base.parameters(), 5.0)
        opt.step()
        step += 1
        run.append(loss.item())
        print(f"step {step}/{STEPS} train_loss {loss.item():.4f}", flush=True)

    loss1 = val_ctc_loss(base, val, alphabet, dev, n=VAL_N)
    cer1 = val_full(base, type("V", (), {"imgs": [val.imgs[i] for i in np.linspace(0, len(val)-1, VAL_N).astype(int)],
                                         "texts": [val.texts[i] for i in np.linspace(0, len(val)-1, VAL_N).astype(int)]})(),
                    alphabet, dev)["cer"]
    dloss = loss1 - loss0
    # allow a tiny numerical wobble; fail if loss clearly rose
    ok = dloss <= 0.02 * max(loss0, 1e-6)
    out = dict(init_val_ctc_loss=loss0, after_val_ctc_loss=loss1, delta=dloss,
               init_subset_cer=cer0, after_subset_cer=cer1, steps=step, train_losses=run,
               lr=LR, encoder_lr=LR * ENC_MULT, frozen_encoder=True, val_n=VAL_N,
               seconds=round(time.time() - t0, 1), ok=ok)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=2)
    print(json.dumps(out, indent=2), flush=True)
    if not ok:
        sys.exit(f"SANITY FAIL: val CTC loss rose {loss0:.4f} -> {loss1:.4f} (delta {dloss:+.4f})")
    print("SANITY OK: val CTC loss did not rise", flush=True)


if __name__ == "__main__":
    main()
