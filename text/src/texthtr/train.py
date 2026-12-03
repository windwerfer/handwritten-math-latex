"""Fine-tune de-htr-web-v2. CTC on log_softmax, AdamW 1e-5, cosine, AMP, early stop on ScaDS val CER.

v3 (lr 1e-4, 30% synth, patience 3) early-stopped at init: every epoch raised ScaDS val CER.
BN is fused into the convs (no running-stat drift). Preprocessing matches the shipped ONNX
([0,1] white=1, H=64, ImageNet inside the net, CTC blank=0). v4 uses a 10x lower LR, a lower
encoder LR than the LSTM/CTC head, a frozen CNN for the first epoch, 10% synth, and patience 6.
"""
import argparse, json, math, os, shutil, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F

from .model import DeHTR2, load_alphabet, n_params
from .load_onnx_weights import load_onnx_weights
from . import data as D, evaluate as E, synth
from .export import export_onnx, try_int8


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default=None)
    p.add_argument("--out", default="out")
    p.add_argument("--time-budget-h", type=float, default=2.0, help="total wall budget incl. final eval/export")
    p.add_argument("--eval-reserve-h", type=float, default=0.25)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--epoch-size", type=int, default=12000)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--encoder-lr-mult", type=float, default=0.1,
                    help="CNN (conv1+layer1-3) LR multiplier vs --lr for the LSTM/CTC head")
    p.add_argument("--freeze-encoder-epochs", type=int, default=1,
                    help="freeze conv1+layer1-3 for this many epochs (head still trains)")
    p.add_argument("--warmup", type=int, default=100, help="linear warmup steps (0 disables)")
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--val-every", type=int, default=0, help="steps between cheap val-subset CERs; 0 = epoch-end only")
    p.add_argument("--val-subset", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="cap each source (local smoke)")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--no-final-eval", action="store_true")
    p.add_argument("--device", default=None)
    return p.parse_args(argv)


def build_data(root, A, alphabet, limit, epoch_size, seed):
    t0 = time.time()
    scads = D.load_scads(root, "train", A, limit)
    val = D.load_scads(root, "val", A, limit)
    fh = D.load_fhswf(root, A, limit_per_shard=limit)
    dh = D.load_dhsd_train(root, A, limit)
    man = json.load(open(root / "data/split_manifest_v1.json"))
    banned = {r["text"] for s in ("val", "test") for r in man["lines"][s]}
    banned = {D.map_text(t, A) for t in banned} - {None}
    texts = D.synth_texts(root, A, scads.texts, fh.texts + dh.texts, banned)
    fonts = synth.list_fonts(root / "fonts") if (root / "fonts").exists() else synth.list_fonts(root / "data/../fonts")
    # --- guard: nothing from Thomas/OnHW/ScaDS val+test may be in the training list
    ids_vt = {r["id"] for s in ("val", "test") for r in man["lines"][s]}
    D.assert_clean(scads.paths + fh.paths + dh.paths + fonts, ids_vt)
    assert not set(scads.texts) & set(), "n/a"
    ds = D.MixDataset(scads, fh, dh, texts, fonts, epoch_size=epoch_size, seed=seed)
    stats = dict(scads_train=len(scads), scads_train_skipped_oov=scads.skipped, scads_val=len(val), fhswf=len(fh),
                 fhswf_skipped_oov=fh.skipped, dhsd_train=len(dh), dhsd_skipped_oov=dh.skipped, synth_texts=len(texts),
                 fonts=len(fonts), per_epoch=ds.counts(), load_s=round(time.time() - t0, 1))
    log("data:", json.dumps(stats))
    return ds, val, stats


def loader(ds, bs, workers, alphabet):
    return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers, drop_last=True,
                                       collate_fn=lambda b: D.collate(b, alphabet), persistent_workers=False,
                                       prefetch_factor=4 if workers else None)


def cer_subset(model, val, alphabet, device, n):
    k = min(n, len(val))
    sel = np.linspace(0, len(val) - 1, k).astype(int)
    hyps = E.predict(model, [val.imgs[i].astype(np.float32) / 255 for i in sel], alphabet, device)
    return E.score([(val.texts[i], h) for i, h in zip(sel, hyps)])["cer"]


def val_full(model, val, alphabet, device):
    hyps = E.predict(model, [a.astype(np.float32) / 255 for a in val.imgs], alphabet, device)
    return E.score(list(zip(val.texts, hyps)))


ENC_PREFIXES = ("conv1.", "layer1.", "layer2.", "layer3.")


def is_encoder_param(name):
    return name.startswith(ENC_PREFIXES) or name.split(".", 1)[0] in {"conv1", "layer1", "layer2", "layer3"}


def set_encoder_trainable(model, flag):
    n = 0
    for name, p in model.named_parameters():
        if is_encoder_param(name):
            p.requires_grad = flag
            n += p.numel()
    return n


def make_optimizer(model, lr, wd, encoder_lr_mult):
    enc, head = [], []
    for name, p in model.named_parameters():
        (enc if is_encoder_param(name) else head).append(p)
    return torch.optim.AdamW(
        [{"params": enc, "lr": lr * encoder_lr_mult}, {"params": head, "lr": lr}],
        weight_decay=wd,
    )


def make_scheduler(opt, warm, total):
    warm = max(0, int(warm))

    def _lr(s):
        # LambdaLR last_epoch starts at -1 and is incremented before the first get_lr; s is 0 on the first step().
        if warm > 0 and s < warm:
            return (s + 1) / warm
        denom = max(1, total - warm)
        t = 0.0 if warm <= 0 else min(1.0, (s - warm) / denom)
        if warm <= 0:
            t = min(1.0, s / max(1, total))
        return 0.5 * (1 + math.cos(math.pi * t)) * 0.99 + 0.01

    return torch.optim.lr_scheduler.LambdaLR(opt, _lr)


@torch.no_grad()
def val_ctc_loss(model, val, alphabet, device, n=None):
    """Mean CTC loss on a val slice (no augmentation). Used for the local LR sanity check and epoch logs."""
    model.eval()
    if n is None or n >= len(val):
        sel = list(range(len(val)))
    else:
        sel = list(np.linspace(0, len(val) - 1, n).astype(int))
    losses, wsum = 0.0, 0
    bs = 8
    for s in range(0, len(sel), bs):
        chunk = sel[s:s + bs]
        batch = [(val.imgs[i].astype(np.float32) / 255, val.texts[i], "val") for i in chunk]
        b = D.collate(batch, alphabet)
        x = b["x"].to(device)
        frames = b["frames"].to(device)
        lg = model(x, frames)
        lp = F.log_softmax(lg.float(), -1).transpose(0, 1)
        loss = F.ctc_loss(lp, b["targets"].to(device), b["frames"], b["t_len"], blank=0, reduction="mean", zero_infinity=True)
        losses += float(loss.item()) * len(chunk)
        wsum += len(chunk)
    return losses / max(wsum, 1)


def main(argv=None):
    a = parse(argv)
    t_start = time.time()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    root = D.find_data_root([a.data_root, "/kaggle/input/text-htr-v1-data", "."])
    cfg = root / "models-ref/dehtr2_config.json"
    alphabet = load_alphabet(cfg); A = set(alphabet)
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    train_deadline = t_start + (a.time_budget_h - a.eval_reserve_h) * 3600
    base = load_onnx_weights(DeHTR2(len(alphabet) + 1), root / "models-ref/dehtr2_model-fp32.onnx").to(dev)
    log(f"params {n_params(base):,} device {dev} gpus {torch.cuda.device_count()}")
    model = torch.nn.DataParallel(base) if dev == "cuda" and torch.cuda.device_count() > 1 else base

    ds, val, stats = build_data(root, A, alphabet, a.limit, a.epoch_size, a.seed)
    steps_per_epoch = max(1, a.epoch_size // a.bs)
    total = steps_per_epoch * a.epochs
    warm = 0 if a.warmup <= 0 else min(a.warmup, max(1, total // 10))
    opt = make_optimizer(base, a.lr, a.wd, a.encoder_lr_mult)
    sched = make_scheduler(opt, warm, total)
    frozen = a.freeze_encoder_epochs > 0
    n_enc = set_encoder_trainable(base, not frozen)
    log(f"lr head {a.lr:.2e} encoder {a.lr * a.encoder_lr_mult:.2e} (x{a.encoder_lr_mult}) "
        f"freeze_encoder_epochs {a.freeze_encoder_epochs} encoder_params {n_enc:,} warmup {warm} total_steps {total}")
    amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    v0 = val_full(base, val, alphabet, dev)
    v0_loss = val_ctc_loss(base, val, alphabet, dev)
    best = v0["cer"]; best_ep = 0; bad = 0
    log(f"epoch 0 (init) ScaDS val CER {100*v0['cer']:.2f}% WER {100*v0['wer']:.1f}%  ctc_loss {v0_loss:.4f}")
    torch.save(dict(model=base.state_dict(), alphabet=alphabet, val_cer=best, epoch=0), out / "best.pt")
    hist = [dict(epoch=0, val_cer=v0["cer"], val_wer=v0["wer"], val_ctc_loss=v0_loss)]
    step, stop_reason = 0, "epochs done"
    for ep in range(1, a.epochs + 1):
        ds.epoch = ep
        want_freeze = ep <= a.freeze_encoder_epochs
        if want_freeze != frozen:
            frozen = want_freeze
            set_encoder_trainable(base, not frozen)
            log(f"encoder {'frozen' if frozen else 'unfrozen'} at epoch {ep}")
        model.train(); t_ep = time.time(); run = []
        for b in loader(ds, a.bs, a.workers, alphabet):
            if time.time() > train_deadline:
                stop_reason = "time budget"; break
            if a.max_steps is not None and step >= a.max_steps:
                stop_reason = "max-steps"; break
            x = b["x"].to(dev, non_blocking=True)
            with torch.autocast(dev if dev == "cuda" else "cpu", dtype=torch.float16 if amp else torch.bfloat16, enabled=amp):
                lg = model(x, b["frames"].to(dev))
            lp = F.log_softmax(lg.float(), -1).transpose(0, 1)
            loss = F.ctc_loss(lp, b["targets"].to(dev), b["frames"], b["t_len"], blank=0, reduction="mean", zero_infinity=True)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(base.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step(); step += 1
            run.append(loss.item())
            if step % a.log_every == 0:
                log(f"ep {ep} step {step} loss {np.mean(run[-a.log_every:]):.4f} lr_enc/head {sched.get_last_lr()[0]:.2e}/{sched.get_last_lr()[-1]:.2e} "
                    f"{(time.time()-t_ep)/len(run):.2f}s/it")
            if a.val_every and step % a.val_every == 0:
                log(f"  val-subset({a.val_subset}) CER {100*cer_subset(base, val, alphabet, dev, a.val_subset):.2f}%")
                model.train()
        else:
            stop_reason = "epochs done"
        v = val_full(base, val, alphabet, dev)
        v_loss = val_ctc_loss(base, val, alphabet, dev)
        hist.append(dict(epoch=ep, step=step, train_loss=float(np.mean(run)) if run else None,
                         val_cer=v["cer"], val_wer=v["wer"], val_ctc_loss=v_loss))
        lrs = sched.get_last_lr()
        log(f"epoch {ep} done ({time.time()-t_ep:.0f}s) ScaDS val CER {100*v['cer']:.2f}% WER {100*v['wer']:.1f}%  "
            f"ctc_loss {v_loss:.4f}  best {100*best:.2f}%  lr_enc/head {lrs[0]:.2e}/{lrs[-1]:.2e}  "
            f"encoder {'frozen' if frozen else 'trainable'}")
        torch.save(dict(model=base.state_dict(), alphabet=alphabet, val_cer=v["cer"], epoch=ep), out / "last.pt")
        if v["cer"] < best:
            best, best_ep, bad = v["cer"], ep, 0
            shutil.copy(out / "last.pt", out / "best.pt"); log("  new best -> best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                stop_reason = f"early stop (patience {a.patience})"; break
        if stop_reason in ("time budget", "max-steps"):
            break
    log(f"training finished: {stop_reason}; best epoch {best_ep} val CER {100*best:.2f}%")
    if not (out / "last.pt").exists():
        torch.save(dict(model=base.state_dict(), alphabet=alphabet, val_cer=best, epoch=0), out / "last.pt")

    # ---- final eval/export with the best checkpoint
    base.load_state_dict(torch.load(out / "best.pt", map_location=dev)["model"])
    summary = dict(stop_reason=stop_reason, best_epoch=best_ep, best_val_cer=best, history=hist, data=stats,
                   params=n_params(base), args=vars(a), train_minutes=round((time.time() - t_start) / 60, 1))
    if not a.no_final_eval:
        res, preds = E.full_eval(base, root, alphabet, dev, log=log)
        summary["eval"] = res
        log("\n" + E.table(res))
        with open(out / "predictions.jsonl", "w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
    export_onnx(base, out / "dehtr2_ft_fp32.onnx", alphabet, log=log)
    shutil.copy(cfg, out / "dehtr2_ft_config.json")
    summary["int8"] = try_int8(out / "dehtr2_ft_fp32.onnx", out / "dehtr2_ft_int8.onnx", log=log)
    summary["total_minutes"] = round((time.time() - t_start) / 60, 1)
    json.dump(summary, open(out / "summary.json", "w"), indent=1, ensure_ascii=False)
    log("done", out)
    return summary


if __name__ == "__main__":
    main()
