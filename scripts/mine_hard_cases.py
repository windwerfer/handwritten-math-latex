"""Mine per-sample CER on the TRAIN split only (greedy decode) for hard-case oversampling.

  python scripts/mine_hard_cases.py --model runs/v5/best --data data/raw --out results/hard_train.csv \\
      --ink-dir data/packed --color-strokes

Writes CSV: sample_id, cer, exact_match, gt, pred. Feed it to scripts/train.py --hard-weights.
Valid/test splits are refused (never mine them: that would leak selection into evaluation).
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import evaluate, files  # noqa: E402
from hw.data import InkArrays, InkEval  # noqa: E402
from hw.metrics import sample_cer  # noqa: E402
from hw.model import load  # noqa: E402

_FORBIDDEN = re.compile(r"(^|[^a-z])(valid|val|validation|test)([^a-z]|$)")


def check_split_name(name: str) -> None:
    """Accept only 'train' or train* names without valid/val/test words; refuse anything else."""
    n = str(name).lower()
    if not n.startswith("train") or _FORBIDDEN.search(n):
        raise SystemExit(f"refusing split {name!r}: hard-case mining is TRAIN only")


def check_parquets(paths) -> None:
    """Refuse parquet files whose filename (or 'split' column, if any) looks like valid/val/test."""
    import pyarrow.parquet as pq
    for p in paths:
        base = Path(p).name.lower()
        if not base.startswith("train") or _FORBIDDEN.search(base):
            raise SystemExit(f"refusing parquet {p}: not a train file")
        if "split" in pq.read_schema(p).names:
            vals = {str(v).lower() for v in pq.read_table(p, columns=["split"]).column("split").unique().to_pylist()}
            if any(_FORBIDDEN.search(v) or not v.startswith("train") for v in vals):
                raise SystemExit(f"refusing parquet {p}: split column has {sorted(vals)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="dir with train*.parquet (only train files are used)")
    ap.add_argument("--out", required=True, help="output CSV")
    ap.add_argument("--ink-dir", required=True, help="packed inks dir (prep_inks.py) holding the train pack")
    ap.add_argument("--ink-split", default="train")
    ap.add_argument("--color-strokes", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    check_split_name(args.ink_split)
    pq_files = files(args.data, "train")
    check_parquets(pq_files)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    args.out = str(out.parent)  # evaluate() expects a dir; we pass save=False and write our own CSV
    args.length_penalty = 0.0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = InkEval(pq_files, InkArrays(args.ink_dir, args.ink_split), color=args.color_strokes,
                 limit=args.limit, seed=args.seed)  # raises unless every scored train row has an ink
    print("device", device, "train rows", len(ds), "colour" if args.color_strokes else "grey", flush=True)
    model, tok = load(args.model); model.to(device)
    _, df = evaluate(model, tok, ds, args, device, "mine_train", beams=1, save=False)
    res = [sample_cer(p, g) for p, g in zip(df["pred"], df["gt"])]
    df["cer"] = [r[0] for r in res]; df["exact_match"] = [r[1] for r in res]
    df[["sample_id", "cer", "exact_match", "gt", "pred"]].to_csv(out, index=False)
    c = df["cer"].to_numpy()
    print(f"n={len(df)} n_hard(cer>0)={int((c > 0).sum())} n_exact={int(df['exact_match'].sum())} "
          f"mean_cer={c.mean():.4f} p95_cer={np.percentile(c, 95):.4f} -> {out}")


if __name__ == "__main__":
    main()
