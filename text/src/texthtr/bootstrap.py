"""Download and arrange v1 training/eval sources into a data root the existing loaders understand.

Large corpora are fetched at runtime (Kaggle dataset processing of the full bundle hangs).
A tiny seed (split manifest, wiki lines, optional src/config) can be copied in first.
"""
from __future__ import annotations

import json, os, shutil, tarfile, time, zipfile, urllib.error, urllib.request
from pathlib import Path

UA = "text-htr-v1-finetune (research; kaggle kernel)"
ZENODO_SCADS = "https://zenodo.org/api/records/18301532/files/scadsai_german_handwriting_line_word_level_v01.tar.gz/content"
ZENODO_DHSD = "https://zenodo.org/api/records/18743313/files/nauman-riaz/DHSD-v1.0.0.zip/content"
HF_ONNX = "https://huggingface.co/naeyn/de-htr-web-v2/resolve/main/model-fp32.onnx"
HF_CFG = "https://huggingface.co/naeyn/de-htr-web-v2/resolve/main/config.json"
HF_FHSWF = [
    f"https://huggingface.co/datasets/fhswf/german_handwriting/resolve/main/data/train-{i:05d}-of-00008.parquet"
    for i in range(8)
]
FONTS = {
    "ArchitectsDaughter-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/architectsdaughter/ArchitectsDaughter-Regular.ttf",
    "Caveat[wght].ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/caveat/Caveat%5Bwght%5D.ttf",
    "CoveredByYourGrace.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/coveredbyyourgrace/CoveredByYourGrace.ttf",
    "GloriaHallelujah.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/gloriahallelujah/GloriaHallelujah.ttf",
    "IndieFlower-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/indieflower/IndieFlower-Regular.ttf",
    "Kalam-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/kalam/Kalam-Regular.ttf",
    "LaBelleAurore.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/labelleaurore/LaBelleAurore.ttf",
    "PatrickHand-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/patrickhand/PatrickHand-Regular.ttf",
    "ReenieBeanie.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/reeniebeanie/ReenieBeanie.ttf",
    "ShadowsIntoLight.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/shadowsintolight/ShadowsIntoLight.ttf",
    "ShadowsIntoLightTwo-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/shadowsintolighttwo/ShadowsIntoLightTwo-Regular.ttf",
    "WaitingfortheSunrise.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/waitingforthesunrise/WaitingfortheSunrise.ttf",
}
GH_RAW = "https://raw.githubusercontent.com/windwerfer/handwritten-math-latex/main/text"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _urlopen(url, timeout=600):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    return urllib.request.urlopen(req, timeout=timeout)


def head_size(url):
    """Return Content-Length if the host provides it, else None. Raises on hard failure."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            ln = r.headers.get("Content-Length")
            return int(ln) if ln else None
    except Exception:
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            cr = r.headers.get("Content-Range") or ""
            if "/" in cr:
                try:
                    return int(cr.split("/")[-1])
                except ValueError:
                    return None
            ln = r.headers.get("Content-Length")
            return int(ln) if ln else None


def download(url, dest: Path, expected=None, retries=5):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if expected is None or dest.stat().st_size == expected:
            log("have", dest.name, dest.stat().st_size)
            return dest
        log("size mismatch, re-download", dest, dest.stat().st_size, "!=", expected)
        dest.unlink()
    tmp = dest.with_suffix(dest.suffix + ".part")
    last = None
    for i in range(1, retries + 1):
        try:
            log(f"download try {i}/{retries}", url)
            with _urlopen(url) as r, tmp.open("wb") as out:
                shutil.copyfileobj(r, out, length=1 << 20)
            if expected is not None and tmp.stat().st_size != expected:
                raise IOError(f"size {tmp.stat().st_size} != expected {expected}")
            tmp.replace(dest)
            log("saved", dest, dest.stat().st_size)
            return dest
        except Exception as e:
            last = e
            log("download failed", e)
            if tmp.exists():
                tmp.unlink()
            time.sleep(min(30, 2 ** i))
    raise RuntimeError(f"failed to download {url}: {last}")


def _find(root: Path, name: str):
    """Return the first path named `name` under root. Follows directory symlinks
    (Path.rglob does not, which hid DHSD train.csv after a symlink extract)."""
    root = Path(root)
    if not root.exists():
        return None
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        if name in filenames or name in dirnames:
            return Path(dirpath) / name
    return None


def ingest_seed(seed, root: Path):
    """Copy tiny seed files (manifest, wiki, src, config) into the data root."""
    if not seed:
        return
    seed = Path(seed)
    if not seed.exists():
        log("seed missing", seed)
        return
    # seed may be a flat folder, or have data/ corpus/ models-ref/ src/
    mapping = [
        ("split_manifest_v1.json", root / "data/split_manifest_v1.json"),
        ("german_wikipedia_lines.txt", root / "data/german_wikipedia_lines.txt"),
        ("german_wikipedia_sources.json", root / "data/german_wikipedia_sources.json"),
        ("dehtr2_config.json", root / "models-ref/dehtr2_config.json"),
        ("config.json", root / "models-ref/dehtr2_config.json"),
        ("LICENSES.md", root / "LICENSES.md"),
    ]
    for fname, dest in mapping:
        src = _find(seed, fname)
        if src and not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            log("seed", fname, "->", dest)
    for t in list(seed.glob("src*.tar*")) + list(seed.glob("** /src*.tar*".replace(" ", ""))):
        dst = Path("/tmp/texthtr-src")
        dst.mkdir(parents=True, exist_ok=True)
        with tarfile.open(t) as tf:
            tf.extractall(dst)
        log("extracted", t, "->", dst)
    srcdir = seed / "src"
    if srcdir.is_dir() and (srcdir / "texthtr").exists():
        out = root / "src"
        if not out.exists():
            shutil.copytree(srcdir, out)
            log("seed src ->", out)


def fetch_github_fallbacks(root: Path):
    """If the tiny seed is missing a file, pull it from the public repo."""
    fallbacks = {
        root / "data/split_manifest_v1.json": f"{GH_RAW}/corpus/split_manifest_v1.json",
        root / "data/german_wikipedia_lines.txt": f"{GH_RAW}/corpus/german_wikipedia_lines.txt",
        root / "models-ref/dehtr2_config.json": f"{GH_RAW}/models-ref/dehtr2_config.json",
    }
    for dest, url in fallbacks.items():
        if dest.exists():
            continue
        try:
            download(url, dest)
        except Exception as e:
            log("github fallback failed for", dest.name, e)


def link_or_copy(src: Path, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    try:
        os.symlink(src, dest)
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dest)
        else:
            shutil.copy2(src, dest)


def cache_lookup(cache: Path | None, *rel):
    if not cache:
        return None
    for p in rel:
        c = Path(cache) / p
        if c.exists():
            return c
    return None


def prepare_scads(root: Path, work: Path, cache=None):
    dest_lines = root / "data/scads/images/lines"
    if dest_lines.exists() and any(dest_lines.glob("*.png")):
        log("scads lines present", sum(1 for _ in dest_lines.glob("*.png")))
        return
    cached = cache_lookup(cache, "data/scads/images/lines", "scads/images/lines")
    if cached and any(Path(cached).glob("*.png")):
        link_or_copy(Path(cached), dest_lines)
        log("scads from cache", dest_lines)
        return
    expected = 243824056
    try:
        sz = head_size(ZENODO_SCADS)
        if sz:
            expected = sz
        log("scads url ok, size", expected)
    except Exception as e:
        log("scads HEAD failed", e)
    archive = work / "scadsai_german_handwriting_line_word_level_v01.tar.gz"
    download(ZENODO_SCADS, archive, expected)
    log("extracting ScaDS line images")
    dest_lines.mkdir(parents=True, exist_ok=True)
    n = 0
    with tarfile.open(archive) as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            # keep only .../images/lines/*.png
            parts = Path(m.name).parts
            if "images" in parts and "lines" in parts and m.name.lower().endswith(".png"):
                fn = Path(m.name).name
                src = tf.extractfile(m)
                if src is None:
                    continue
                (dest_lines / fn).write_bytes(src.read())
                n += 1
    log("extracted", n, "ScaDS line pngs")


def prepare_dhsd(root: Path, work: Path, cache=None):
    dest = root / "data/dhsd"
    if dest.exists() and _find(dest, "train.csv"):
        log("dhsd present", _find(dest, "train.csv"))
        return
    cached = cache_lookup(cache, "data/dhsd", "dhsd")
    if cached and _find(cached, "train.csv"):
        link_or_copy(Path(cached), dest)
        log("dhsd from cache", dest)
        return
    expected = 71869384
    try:
        sz = head_size(ZENODO_DHSD)
        if sz:
            expected = sz
        log("dhsd url ok, size", expected)
    except Exception as e:
        log("dhsd HEAD failed", e)
    archive = work / "DHSD-v1.0.0.zip"
    download(ZENODO_DHSD, archive, expected)
    ext = work / "dhsd_raw"
    if ext.exists():
        shutil.rmtree(ext)
    ext.mkdir(parents=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(ext)
    csvp = _find(ext, "train.csv")
    if not csvp:
        # log archive layout to diagnose unexpected zips
        try:
            with zipfile.ZipFile(archive) as zf:
                csvs = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            log("DHSD zip has no train.csv; csv members:", csvs[:20], "n", len(csvs))
        except Exception as e:
            log("could not list DHSD zip", e)
        raise FileNotFoundError("train.csv not found in DHSD zip")
    dest.mkdir(parents=True, exist_ok=True)
    # Copy the folder (do not symlink). Path.rglob does not follow dir symlinks,
    # so a symlink child made summarize() report train.csv as missing on Kaggle.
    target = dest / csvp.parent.name
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(csvp.parent, target)
    found = _find(dest, "train.csv")
    log("dhsd extracted", target, "train.csv", found)
    if not found:
        raise FileNotFoundError(f"train.csv not visible under {dest} after copy")


def prepare_fhswf(root: Path, work: Path, cache=None):
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    for i, url in enumerate(HF_FHSWF):
        dest = data / f"fhswf_{i}.parquet"
        if dest.exists() and dest.stat().st_size > 0:
            log("have", dest.name, dest.stat().st_size)
            continue
        cached = cache_lookup(cache, f"data/fhswf_{i}.parquet", f"fhswf_{i}.parquet")
        expected = None
        try:
            expected = head_size(url)
            log("fhswf", i, "url ok, size", expected)
        except Exception as e:
            log("fhswf HEAD failed", i, e)
        if cached and cached.exists() and (expected is None or cached.stat().st_size == expected or expected is None):
            if expected is None or cached.stat().st_size == expected:
                link_or_copy(cached, dest)
                log("fhswf from cache", dest.name, dest.stat().st_size)
                continue
        download(url, dest, expected)


def prepare_fonts(root: Path, cache=None):
    dest = root / "fonts"
    dest.mkdir(parents=True, exist_ok=True)
    cached_dir = cache_lookup(cache, "fonts")
    for name, url in FONTS.items():
        out = dest / name
        if out.exists() and out.stat().st_size > 0:
            continue
        c = (Path(cached_dir) / name) if cached_dir else None
        expected = None
        try:
            expected = head_size(url)
        except Exception as e:
            log("font HEAD failed", name, e)
        if c and c.exists() and (expected is None or c.stat().st_size == expected):
            shutil.copy2(c, out)
            continue
        download(url, out, expected)
    n = len(list(dest.glob("*.ttf")))
    log("fonts", n)
    if n < 8:
        raise RuntimeError(f"expected >=8 OFL fonts, got {n}")


def prepare_model(root: Path, cache=None):
    dest = root / "models-ref"
    dest.mkdir(parents=True, exist_ok=True)
    onnx = dest / "dehtr2_model-fp32.onnx"
    cfg = dest / "dehtr2_config.json"
    if not onnx.exists():
        c = cache_lookup(cache, "models-ref/dehtr2_model-fp32.onnx", "models/dehtr2_model-fp32.onnx")
        expected = None
        try:
            expected = head_size(HF_ONNX)
            log("onnx url ok, size", expected)
        except Exception as e:
            log("onnx HEAD failed", e)
        if c and (expected is None or c.stat().st_size == expected):
            link_or_copy(c, onnx)
        else:
            download(HF_ONNX, onnx, expected)
    if not cfg.exists():
        c = cache_lookup(cache, "models-ref/dehtr2_config.json", "models/dehtr2_config.json")
        if c:
            shutil.copy2(c, cfg)
        else:
            download(HF_CFG, cfg)
    log("model", onnx, onnx.stat().st_size, "config", cfg, cfg.stat().st_size)


def summarize(root: Path) -> dict:
    root = Path(root)
    lines = list((root / "data/scads/images/lines").glob("*.png")) if (root / "data/scads/images/lines").exists() else []
    fh = list((root / "data").glob("fhswf_*.parquet"))
    wiki = root / "data/german_wikipedia_lines.txt"
    man = root / "data/split_manifest_v1.json"
    fonts = list((root / "fonts").glob("*.ttf"))
    dhsd = _find(root / "data/dhsd", "train.csv") if (root / "data/dhsd").exists() else None
    info = dict(
        scads_line_pngs=len(lines),
        fhswf_shards=len(fh),
        fhswf_bytes=sum(p.stat().st_size for p in fh),
        dhsd_train_csv=str(dhsd) if dhsd else None,
        wiki_lines=sum(1 for _ in open(wiki, encoding="utf-8")) if wiki.exists() else 0,
        manifest=man.exists(),
        fonts=len(fonts),
        onnx=(root / "models-ref/dehtr2_model-fp32.onnx").exists(),
        config=(root / "models-ref/dehtr2_config.json").exists(),
    )
    if man.exists():
        m = json.loads(man.read_text())
        info["manifest_counts"] = {k: len(m["lines"][k]) for k in m["lines"]}
    log("prepare summary", json.dumps(info))
    return info


def prepare(root, seed=None, cache=None, work=None) -> Path:
    """Build a complete data root. `cache` may point at an existing checkout to skip large transfers after URL checks."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "data").mkdir(exist_ok=True)
    work = Path(work or (root / "_dl"))
    work.mkdir(parents=True, exist_ok=True)
    cache = Path(cache) if cache else None
    log("prepare root", root, "seed", seed, "cache", cache)
    ingest_seed(seed, root)
    fetch_github_fallbacks(root)
    if not (root / "data/split_manifest_v1.json").exists():
        raise FileNotFoundError("split_manifest_v1.json missing (tiny seed or GitHub fallback failed)")
    prepare_model(root, cache)
    prepare_fonts(root, cache)
    prepare_scads(root, work, cache)
    try:
        prepare_dhsd(root, work, cache)
    except Exception as e:
        log("WARNING: DHSD prepare failed after retries:", repr(e),
            "; continuing without DHSD (its 10% mix share will go to ScaDS and fhswf)")
    prepare_fhswf(root, work, cache)
    info = summarize(root)
    if info["scads_line_pngs"] < 5000:
        raise RuntimeError(f"too few ScaDS line images: {info['scads_line_pngs']}")
    if info["fhswf_shards"] < 8:
        raise RuntimeError(f"expected 8 fhswf shards, got {info['fhswf_shards']}")
    if not info["dhsd_train_csv"]:
        log("WARNING: DHSD train.csv missing; training will redistribute its 10% share to ScaDS and fhswf")
    if info["fonts"] < 8:
        raise RuntimeError("fonts missing")
    if not info["onnx"] or not info["manifest"]:
        raise RuntimeError("model or manifest missing")
    return root


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seed", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--work", default=None)
    a = ap.parse_args()
    prepare(a.root, seed=a.seed, cache=a.cache, work=a.work)
