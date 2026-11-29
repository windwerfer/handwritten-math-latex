"""Fine-tune Texo (alephpi/FormulaNet, 20M) on MathWriting and evaluate.

Data dir must contain train*.parquet, valid*.parquet (or val*.parquet) and test*.parquet,
either our subset format or HF deepcopy/MathWriting-human parquet shards.

  python scripts/train.py --data data/subset --model models/texo --out runs/smoke \\
      --train-limit 50 --test-limit 20 --max-steps 10 --batch-size 4

Labels/preds are canonicalised with hw.normalize (training targets and scoring).
Writes to --out: metrics.json, predictions_*.csv, samples/*.png, train_log.csv,
best/ (best valid-CER checkpoint) and last/ (unless --no-save).
"""
import argparse
import glob
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hw.data import InkArrays, InkEval, MathWritingParquet, MixedTrain, MixSampler, load_hard_weights, make_collate  # noqa: E402
from hw.latex_tok import from_texo, to_texo  # noqa: E402
from hw.metrics import scores  # noqa: E402
from hw.model import load, loss_fn, predict  # noqa: E402


def files(d, *prefixes):
    out = []
    for p in prefixes:
        out += sorted(glob.glob(str(Path(d) / f"{p}*.parquet")))
    assert out, f"no {prefixes} parquet in {d}"
    return out


def evaluate(model, tok, ds, args, device, tag, beams=1, save=True):
    model.eval()
    # few, non-persistent eval workers (train workers stay alive during eval)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.eval_batch_size, shuffle=False,
                                     num_workers=min(2, args.workers), collate_fn=make_collate(tok))
    rows, t0 = [], time.time()
    for b in dl:
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            raw = predict(model, tok, b["pixel_values"], device, max_length=args.max_len,
                          num_beams=beams, length_penalty=getattr(args, "length_penalty", 0.0))
        for i, r, gt in zip(b["idx"], raw, b["latex"]):
            rows.append({"idx": i, "sample_id": str(ds.sample_id[i]), "gt": gt,
                         "pred": from_texo(r), "pred_tokens": r})
    df = pd.DataFrame(rows)
    m = scores(list(df["pred"]), list(df["gt"]))
    m["beams"] = beams
    m["seconds"] = round(time.time() - t0, 1)
    if save:
        df.to_csv(Path(args.out) / f"predictions_{tag}.csv", index=False)
    print(f"[{tag}] {m}", flush=True)
    return m, df


def save_samples(ds, dfs: dict, out, n=12):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    first = next(iter(dfs.values()))
    for k in range(min(n, len(first))):
        r = first.iloc[k]
        fig = plt.figure(figsize=(8, 3.4))
        ax = fig.add_axes([0, 0.4, 1, 0.6]); ax.imshow(ds.image(int(r["idx"]))); ax.axis("off")
        lines = [f"{'GT':<11} {from_texo(to_texo(r['gt']))}"]
        for name, df in dfs.items():
            lines.append(f"{name:<11} {df.iloc[k]['pred']}")
        fig.text(0.01, 0.02, "\n".join(lines), family="monospace", fontsize=8, va="bottom")
        fig.savefig(out / f"{k:02d}_{r['sample_id']}.png", dpi=100); plt.close(fig)


def bare(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/subset")
    ap.add_argument("--model", default="models/texo")
    ap.add_argument("--out", default="runs/smoke")
    ap.add_argument("--train-limit", type=int)
    ap.add_argument("--valid-limit", type=int, help="random valid subset used for per-epoch selection")
    ap.add_argument("--test-limit", type=int)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N optimizer steps (0 = off)")
    ap.add_argument("--time-budget-h", type=float, default=0,
                    help="cap training wall time; epochs are reduced to fit (0 = off)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--beams", type=int, nargs="*", default=[1], help="beam sizes for final test eval")
    ap.add_argument("--length-penalty", type=float, default=0.0,
                    help="HF beam length_penalty (alpha). 0.0 beat the default 1.0 on v2; see results/decode_v2/")
    ap.add_argument("--final-full-valid", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--skip-zeroshot", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--data-parallel", action="store_true", help="nn.DataParallel over all GPUs")
    ap.add_argument("--bn-train", action="store_true",
                    help="update BatchNorm running stats (default: keep pretrained stats frozen)")
    ap.add_argument("--freeze-encoder", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ink-dir", help="packed inks (scripts/prep_inks.py); enables human-ink + synthetic mixing")
    ap.add_argument("--synth-ratio", type=float, default=1.0, help="synthetic samples per human sample per epoch")
    ap.add_argument("--human-image-prob", type=float, default=0.5,
                    help="prob. a human sample uses the deepcopy image instead of its augmented ink render")
    ap.add_argument("--aug-strength", type=float, default=1.0)
    ap.add_argument("--color-strokes", action="store_true",
                    help="encode stroke time/direction/ink as RGB; render official valid/test from InkML")
    ap.add_argument("--color-mix", type=float, default=1.0,
                    help="with --color-strokes, fraction of ink renders that keep colour (rest greyscale InkML)")
    ap.add_argument("--hard-weights", help="CSV from scripts/mine_hard_cases.py (train split): oversample hard human samples")
    ap.add_argument("--hard-mult", type=float, default=3.0, help="sampling weight of samples with CER>0")
    ap.add_argument("--hard-floor", type=float, default=1.0, help="minimum sampling weight")
    ap.add_argument("--eval-plain-images", action="store_true",
                    help="also evaluate beam search on greyscale InkML and deepcopy parquet images")
    args = ap.parse_args()
    if args.hard_weights and not args.ink_dir:
        raise SystemExit("--hard-weights requires --ink-dir (it feeds MixSampler)")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import transformers
    print("device", device, torch.cuda.device_count(), "torch", torch.__version__,
          "transformers", transformers.__version__, flush=True)

    model, tok = load(args.model)
    model.to(device)
    print("params (M)", sum(p.numel() for p in model.parameters()) / 1e6, flush=True)
    d = Path(args.data)
    train = MathWritingParquet(files(d, "train"), train=True, limit=args.train_limit)
    valid_files, test_files = files(d, "valid", "val-"), files(d, "test")
    if args.color_strokes:
        if not args.ink_dir:
            raise SystemExit("--color-strokes requires --ink-dir with train/synthetic/valid/test packs")
        valid = InkEval(valid_files, InkArrays(args.ink_dir, "valid"), color=True, limit=args.valid_limit, seed=args.seed)
        test = InkEval(test_files, InkArrays(args.ink_dir, "test"), color=True, limit=args.test_limit, seed=args.seed)
        print("color-strokes: valid/test rendered from InkML (deterministic)", flush=True)
    else:
        valid = MathWritingParquet(valid_files, limit=args.valid_limit)
        test = MathWritingParquet(test_files, limit=args.test_limit)
    print("sizes", len(train), len(valid), len(test), flush=True)

    metrics = {"args": vars(args)}
    preds = {}
    if not args.skip_zeroshot:
        metrics["test_zeroshot"], preds["zero-shot"] = evaluate(model, tok, test, args, device, "zeroshot")

    if args.freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad = False
    net = torch.nn.DataParallel(model) if args.data_parallel and torch.cuda.device_count() > 1 else model
    sampler = None
    if args.ink_dir:
        hinks = InkArrays(args.ink_dir, "train") if Path(args.ink_dir, "train_meta.parquet").exists() else None
        synth = InkArrays(args.ink_dir, "synthetic") if Path(args.ink_dir, "synthetic_meta.parquet").exists() else None
        train = MixedTrain(train, hinks, synth, args.human_image_prob, args.aug_strength,
                           color=args.color_strokes, color_mix=args.color_mix)
        hard_w = None
        if args.hard_weights:
            hard_w = load_hard_weights(args.hard_weights, train.human.sample_id, args.hard_mult, args.hard_floor)
            n_hard = int((hard_w > 1.0).sum())
            print(f"hard weights: {n_hard} hard / {len(hard_w) - n_hard} easy of {len(hard_w)}, "
                  f"mean weight {hard_w.mean():.3f} (mult {args.hard_mult}, floor {args.hard_floor})", flush=True)
        sampler = MixSampler(train, args.synth_ratio, args.seed, human_weights=hard_w)
        print(f"mixed train: human {train.n_h} (with ink {(train.h2ink >= 0).sum()}), synthetic pool {train.n_s}, "
              f"per epoch {len(sampler)} samples, color={args.color_strokes} mix={args.color_mix} "
              f"p_img={train.p_img}", flush=True)
        metrics["mix"] = {"human": train.n_h, "human_with_ink": int((train.h2ink >= 0).sum()),
                          "synthetic_pool": train.n_s, "per_epoch": len(sampler)}
    dl = torch.utils.data.DataLoader(train, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler,
                                     drop_last=True,
                                     num_workers=args.workers, collate_fn=make_collate(tok, args.max_len),
                                     persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None)
    plan = {"epochs": args.epochs, "total": args.max_steps or args.epochs * len(dl)}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / args.warmup) *
                                              0.5 * (1 + math.cos(math.pi * min(s, plan["total"]) / plan["total"])))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    log, step, t0, best = [], 0, time.time(), None
    budget_s = args.time_budget_h * 3600
    ep = 0
    while ep < plan["epochs"]:
        model.train()
        if not args.bn_train:  # small fine-tuning batches give bad BN statistics
            for mod in model.modules():
                if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                    mod.eval()
        for b in dl:
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = loss_fn(net, b, device)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); step += 1
            if step % 50 == 0 or step == 1:
                log.append({"step": step, "epoch": ep, "loss": loss.item(), "lr": sched.get_last_lr()[0],
                            "elapsed_s": round(time.time() - t0, 1)})
                print(log[-1], flush=True)
            if step == 300 and budget_s and not args.max_steps:
                # estimate epoch time from the first 300 steps (+ ~3% for eval) and fit the budget
                ep_s = (time.time() - t0) / 300 * len(dl) * 1.03
                fit = max(1, int(budget_s // ep_s))
                if fit < plan["epochs"]:
                    plan["epochs"] = fit; plan["total"] = fit * len(dl)
                print(f"[plan] ~{ep_s/60:.1f} min/epoch, {len(dl)} steps/epoch, budget {args.time_budget_h}h "
                      f"-> {plan['epochs']} epochs ({plan['total']} steps)", flush=True)
                metrics["plan"] = {"min_per_epoch": round(ep_s / 60, 1), "steps_per_epoch": len(dl), **plan}
            if args.max_steps and step >= args.max_steps:
                break
        m, _ = evaluate(model, tok, valid, args, device, f"valid_ep{ep}", save=True)
        metrics.setdefault("valid", []).append({"epoch": ep, "step": step,
                                                "elapsed_min": round((time.time() - t0) / 60, 1), **m})
        if not args.no_save and (best is None or m["cer"] < best["cer"]):
            best = {"epoch": ep, **m}
            model.save_pretrained(out / "best"); tok.save_pretrained(out / "best")
        metrics["best_valid"] = best
        pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
        ep += 1
        if args.max_steps and step >= args.max_steps:
            break
    metrics["train_seconds"] = round(time.time() - t0, 1)
    metrics["epochs_done"] = ep
    if not args.no_save:
        model.save_pretrained(out / "last"); tok.save_pretrained(out / "last")
        if best is not None:  # evaluate the best checkpoint
            model, tok = load(out / "best"); model.to(device)
    try:  # final evals: never lose the trained checkpoints because of an eval error
        for nb in args.beams:
            tag = f"finetuned_beam{nb}"
            metrics[f"test_{tag}"], preds[f"ft beam{nb}"] = evaluate(model, tok, test, args, device, tag, beams=nb)
            (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
        if args.final_full_valid:
            if args.color_strokes:
                fv = InkEval(files(d, "valid", "val-"), InkArrays(args.ink_dir, "valid"), color=True)
            else:
                fv = MathWritingParquet(files(d, "valid", "val-"))
            metrics["valid_full_beam1"], _ = evaluate(model, tok, fv, args, device, "valid_full", save=False)
        if args.eval_plain_images:
            # robustness: the same official labels, greyscale InkML and deepcopy photos
            if args.ink_dir and Path(args.ink_dir, "test_meta.parquet").exists():
                grey = InkEval(files(d, "test"), InkArrays(args.ink_dir, "test"), color=False)
                for nb in args.beams:
                    tag = f"grey_ink_beam{nb}"
                    metrics[f"test_{tag}"], _ = evaluate(model, tok, grey, args, device, tag, beams=nb)
                    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
            deep = MathWritingParquet(files(d, "test"))
            for nb in args.beams:
                tag = f"deepcopy_beam{nb}"
                metrics[f"test_{tag}"], _ = evaluate(model, tok, deep, args, device, tag, beams=nb)
                (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
        save_samples(test, preds, out / "samples")
    except Exception as e:  # noqa: BLE001
        import traceback; traceback.print_exc()
        metrics["final_eval_error"] = repr(e)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "args"}, indent=2))


if __name__ == "__main__":
    main()
