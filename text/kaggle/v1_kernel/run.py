"""Kaggle driver: text-htr v1 fine-tune of de-htr-web-v2.
Data from /kaggle/input/text-htr-v1-data/ (or --data-root). The dataset also carries the code (src/texthtr or src.tar.gz)."""
import argparse, glob, json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path

T0 = time.time()
SESSION_CAP_H = 12.0
SESSION_RESERVE_H = 11.2          # same as the math kernels: never plan beyond this wall time


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # noqa
        return f"<{e}>"


def _has_manifest(c):
    return c and (Path(c) / "data/split_manifest_v1.json").exists()


def unpack_input(src, dest):
    """Kaggle --dir-mode zip leaves data.zip etc. under a read-only input dir. Materialize into dest."""
    src, dest = Path(src), Path(dest)
    if _has_manifest(dest):
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    for z in list(src.glob("*.zip")) + list(src.glob("*.tar")) + list(src.glob("*.tar.gz")):
        name = z.name
        for ext in (".tar.gz", ".tar", ".zip"):
            if name.endswith(ext):
                name = name[: -len(ext)]; break
        target = dest / name
        if not target.exists() or not any(target.iterdir()) if target.exists() else True:
            target.mkdir(exist_ok=True)
            shutil.unpack_archive(z, target)
            # if the archive already contained the folder name, flatten one level
            nested = target / name
            if nested.is_dir() and not (target / "split_manifest_v1.json").exists() and (nested / "split_manifest_v1.json").exists():
                for p in nested.iterdir():
                    shutil.move(str(p), str(target / p.name))
    for item in src.iterdir():
        if item.suffix.lower() in {".zip", ".tar"} or item.name.endswith(".tar.gz"):
            continue
        out = dest / item.name
        if not out.exists():
            if item.is_dir():
                shutil.copytree(item, out, dirs_exist_ok=True)
            else:
                shutil.copy2(item, out)
    return dest


def locate_root(explicit):
    cands = [explicit, "/kaggle/input/text-htr-v1-data", "/kaggle/input/datasets/windwerfer/text-htr-v1-data", os.getcwd()]
    for c in cands:
        if _has_manifest(c):
            return Path(c)
    # Input is often read-only and directories arrive as *.zip
    if Path("/kaggle/input/text-htr-v1-data").exists():
        unpacked = unpack_input("/kaggle/input/text-htr-v1-data", "/kaggle/working/bundle")
        if _has_manifest(unpacked):
            return unpacked
    hits = glob.glob("/kaggle/input/**/split_manifest_v1.json", recursive=True) if Path("/kaggle/input").exists() else []
    for h in hits:
        return Path(h).parent.parent
    sys.exit(f"data root not found; tried {cands} (+ zip unpack + glob under /kaggle/input)")


def locate_code(root):
    for c in (root / "src", root / "code/src"):
        if (c / "texthtr").exists():
            return c
    for t in list(root.glob("src*.tar*")) + list(root.glob("code*.tar*")) + list(root.glob("*/src*.tar*")):
        dst = Path("/tmp/code"); dst.mkdir(exist_ok=True)
        with tarfile.open(t) as tf:
            tf.extractall(dst)
        for c in dst.rglob("texthtr"):
            if (c / "train.py").exists():
                return c.parent
    here = Path(__file__).resolve().parents[2] / "src"
    if (here / "texthtr").exists():
        return here
    sys.exit("texthtr package not found in dataset (expected src/texthtr or src.tar.gz)")


def ensure_pkgs():
    need = []
    for mod, pipname in (("onnx", "onnx"), ("onnxruntime", "onnxruntime"), ("pyarrow", "pyarrow"), ("cv2", "opencv-python-headless"), ("PIL", "pillow")):
        try:
            __import__(mod)
        except ImportError:
            need.append(pipname)
    if need:
        print("pip install", need, flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--time-budget-h", type=float, default=6.5, help="train+final eval/export; capped by session reserve")
    ap.add_argument("--eval-reserve-h", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="cap each data source (debug)")
    ap.add_argument("--max-steps", type=int, default=None)
    a, extra = ap.parse_known_args()

    print("start", time.strftime("%Y-%m-%d %H:%M:%S %Z"), flush=True)
    print(sh("nvidia-smi -L") or "no nvidia-smi", flush=True)
    ensure_pkgs()
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "gpus", torch.cuda.device_count(), flush=True)
    if torch.cuda.is_available():
        try:
            (torch.ones(8, device="cuda") @ torch.ones(8, device="cuda")).item()
            for i in range(torch.cuda.device_count()):
                print(f"gpu{i}", torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i), flush=True)
        except Exception as e:  # noqa  (e.g. torch build without sm_60 on P100)
            sys.exit(f"CUDA unusable ({e}); aborting instead of training on CPU")

    root = locate_root(a.data_root)
    code = locate_code(root)
    sys.path.insert(0, str(code))
    print("data root", root, "| code", code, flush=True)
    out = Path(a.out or ("/kaggle/working" if Path("/kaggle/working").exists() else "."))
    out.mkdir(parents=True, exist_ok=True)

    from texthtr import smoke, train
    # 3. smoke gate (aborts via assertion if torch != onnx or CER is wild)
    model, sp, so, mism, maxd = smoke.run(root, n=12)
    json.dump(dict(torch_cer=sp["cer"], onnx_cer=so["cer"], mismatches=mism, max_logit_diff=maxd), open(out / "smoke.json", "w"))
    del model
    if a.smoke_only:
        return

    budget = min(a.time_budget_h, SESSION_RESERVE_H - (time.time() - T0) / 3600)
    print(f"time budget {budget:.2f}h (cap {SESSION_RESERVE_H}h of {SESSION_CAP_H}h session), eval reserve {a.eval_reserve_h}h", flush=True)
    targs = ["--data-root", str(root), "--out", str(out), "--time-budget-h", f"{budget:.4f}",
             "--eval-reserve-h", str(a.eval_reserve_h), "--epochs", str(a.epochs), "--workers", str(min(4, os.cpu_count() or 1))]
    if a.limit:
        targs += ["--limit", str(a.limit)]
    if a.max_steps:
        targs += ["--max-steps", str(a.max_steps)]
    summ = train.main(targs + extra)

    # 6. scores table (also printed by train.main)
    from texthtr import evaluate as E
    if "eval" in summ:
        print("\n=== FINAL SCORES (best.pt by ScaDS val CER) ===\n" + E.table(summ["eval"]), flush=True)
    print("files:", sorted(p.name for p in out.iterdir()), "| total min", round((time.time() - T0) / 60, 1))


if __name__ == "__main__":
    main()
