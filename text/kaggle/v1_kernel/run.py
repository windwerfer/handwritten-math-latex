"""Kaggle driver: text-htr v1 fine-tune of de-htr-web-v2.

Downloads ScaDS (Zenodo), fhswf (HF), DHSD (Zenodo), de-htr-web-v2 (HF) and OFL
fonts (Google Fonts GitHub) at runtime. A tiny seed dataset carries the writer
split manifest, Wikipedia text pool, and the texthtr package. Thomas/OnHW eval
are skipped in-kernel (scored later on the box from the exported weights).
"""
import argparse, glob, json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path

T0 = time.time()
SESSION_CAP_H = 12.0
SESSION_RESERVE_H = 11.2


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # noqa
        return f"<{e}>"


def ensure_pkgs():
    need = []
    for mod, pipname in (("onnx", "onnx"), ("onnxruntime", "onnxruntime"), ("pyarrow", "pyarrow"),
                         ("cv2", "opencv-python-headless"), ("PIL", "pillow")):
        try:
            __import__(mod)
        except ImportError:
            need.append(pipname)
    if need:
        print("pip install", need, flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=False)


def locate_seed():
    """Return the folder that directly contains split_manifest_v1.json (not a parent of it)."""
    cands = [
        Path("/kaggle/input/text-htr-v1-seed"),
        Path("/kaggle/input/datasets/windwerfer/text-htr-v1-seed"),
        Path(__file__).resolve().parent / "seed",
        Path("/workspace/text-htr-train/kaggle/stage/text-htr-v1-seed"),
    ]
    for c in cands:
        if c and c.exists() and (c / "split_manifest_v1.json").exists():
            return c
    # search, but return the file's parent, never a higher directory
    roots = [Path("/kaggle/input")] if Path("/kaggle/input").exists() else []
    roots += [Path(__file__).resolve().parent, Path("/workspace/text-htr-train")]
    for root in roots:
        if not root.exists():
            continue
        for hit in root.rglob("split_manifest_v1.json"):
            return hit.parent
    return None


def locate_code(root, seed):
    def extract_tarballs(bases):
        dst = Path("/tmp/texthtr-src")
        dst.mkdir(parents=True, exist_ok=True)
        for base in bases:
            if not base or not Path(base).exists():
                continue
            for t in list(Path(base).rglob("src*.tar*")) + list(Path(base).glob("src*.tar*")):
                try:
                    with tarfile.open(t) as tf:
                        tf.extractall(dst)
                    print("extracted", t, "->", dst, flush=True)
                except Exception as e:  # noqa
                    print("extract failed", t, e, flush=True)
        return dst

    search = [
        Path("/tmp/texthtr-src"),
        Path("/tmp/texthtr-src/src"),
        Path(root) / "src" if root else None,
        Path(seed) if seed else None,
        Path(seed) / "src" if seed else None,
        Path("/kaggle/input/text-htr-v1-seed"),
        Path("/kaggle/input"),
        Path(__file__).resolve().parent,
    ]
    def find_in(c):
        if not c or not Path(c).exists():
            return None
        c = Path(c)
        if (c / "texthtr" / "train.py").exists():
            return c
        for hit in c.rglob("texthtr/train.py"):
            return hit.parent.parent
        return None

    for c in search:
        found = find_in(c)
        if found:
            return found
    extract_tarballs([seed, Path("/kaggle/input"), Path(__file__).resolve().parent, Path(root) if root else None])
    for c in search + [Path("/tmp/texthtr-src")]:
        found = find_in(c)
        if found:
            return found
    # debug listing to diagnose mount layout if this still fails
    inp = Path("/kaggle/input")
    if inp.exists():
        print("input tree (depth 4):", flush=True)
        for p in sorted(inp.rglob("*")):
            try:
                rel = p.relative_to(inp)
                if len(rel.parts) <= 4:
                    print(" ", rel, flush=True)
            except Exception:
                pass
    sys.exit("texthtr package not found (expected src/texthtr in the tiny seed or next to run.py)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None, help="existing prepared root (skip prepare if complete)")
    ap.add_argument("--seed", default=None)
    ap.add_argument("--cache", default=None, help="local checkout used to skip large downloads after URL checks")
    ap.add_argument("--out", default=None)
    ap.add_argument("--time-budget-h", type=float, default=2.0)
    ap.add_argument("--eval-reserve-h", type=float, default=0.25)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--no-final-eval", action="store_true")
    a, extra = ap.parse_known_args()

    print("start", time.strftime("%Y-%m-%d %H:%M:%S %Z"), flush=True)
    print(sh("nvidia-smi -L") or "no nvidia-smi", flush=True)
    ensure_pkgs()
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "gpus", torch.cuda.device_count(), flush=True)
    on_kaggle = Path("/kaggle/working").exists()
    if torch.cuda.is_available():
        try:
            (torch.ones(8, device="cuda") @ torch.ones(8, device="cuda")).item()
            for i in range(torch.cuda.device_count()):
                print(f"gpu{i}", torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i), flush=True)
        except Exception as e:  # noqa  (e.g. torch build without sm_60 on P100)
            sys.exit(f"CUDA unusable ({e}); aborting instead of training on CPU")
    elif on_kaggle:
        sys.exit("CUDA not available on a Kaggle GPU session; aborting instead of training on CPU")

    seed = Path(a.seed) if a.seed else locate_seed()
    print("seed", seed, flush=True)
    code = locate_code(Path(a.data_root or "."), seed)
    sys.path.insert(0, str(code))
    print("code", code, flush=True)

    from texthtr import bootstrap, smoke, train

    out = Path(a.out or ("/kaggle/working" if on_kaggle else "out"))
    out.mkdir(parents=True, exist_ok=True)
    root = Path(a.data_root) if a.data_root else (Path("/kaggle/working/bundle") if on_kaggle else out / "bundle")
    cache = a.cache
    if cache is None and not on_kaggle:
        # local dry-run default: reuse already-fetched trees after URL checks
        for c in ("/workspace/text-htr-train", "/workspace/text-htr-baseline"):
            if Path(c).exists():
                cache = c
                break
    bootstrap.prepare(root, seed=seed, cache=cache)
    if a.prepare_only:
        print("prepare-only done", root, flush=True)
        return

    print("data root", root, "| code", code, flush=True)
    model, sp, so, mism, maxd = smoke.run(root, n=12)
    json.dump(dict(torch_cer=sp["cer"], onnx_cer=so["cer"], mismatches=mism, max_logit_diff=maxd),
              open(out / "smoke.json", "w"))
    del model
    if a.smoke_only:
        return

    budget = min(a.time_budget_h, SESSION_RESERVE_H - (time.time() - T0) / 3600)
    print(f"time budget {budget:.2f}h (cap {SESSION_RESERVE_H}h of {SESSION_CAP_H}h session), eval reserve {a.eval_reserve_h}h", flush=True)
    targs = ["--data-root", str(root), "--out", str(out), "--time-budget-h", f"{budget:.4f}",
             "--eval-reserve-h", str(a.eval_reserve_h), "--epochs", str(a.epochs),
             "--workers", str(min(4, os.cpu_count() or 1))]
    if a.limit:
        targs += ["--limit", str(a.limit)]
    if a.max_steps:
        targs += ["--max-steps", str(a.max_steps)]
    if a.no_final_eval:
        targs += ["--no-final-eval"]
    summ = train.main(targs + extra)

    from texthtr import evaluate as E
    if "eval" in summ:
        print("\n=== FINAL SCORES (best.pt by ScaDS val CER) ===\n" + E.table(summ["eval"]), flush=True)
        if "onhw_black_h64" not in summ["eval"] or "thomas_black_h64" not in summ["eval"]:
            print("OnHW and/or Thomas were not in the kernel bundle; score them on the box from the exported ONNX.", flush=True)
    print("files:", sorted(p.name for p in out.iterdir()), "| total min", round((time.time() - T0) / 60, 1))


if __name__ == "__main__":
    main()
