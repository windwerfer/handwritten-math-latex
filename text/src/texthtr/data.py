"""Training data: ScaDS train lines, fhswf, DHSD train, font synth, stroke synth. Eval-only data is never touched here."""
import csv, io, json, re
from pathlib import Path
import numpy as np, torch
import pyarrow.parquet as pq
from PIL import Image
from .render import prep_pil, pad_batch
from .text import map_text
from .augment import augment
from . import synth

FORBIDDEN = ("thomas", ".xnote", "onhw", "sentences_de")


def assert_clean(train_paths, forbidden_ids=()):
    """Refuse to train if any train file path names Thomas/OnHW eval data or ScaDS val/test ids."""
    for p in train_paths:
        s = str(p).lower()
        assert not any(f in s for f in FORBIDDEN), f"FORBIDDEN eval data in train list: {p}"
    bad = set(map(str, train_paths)) & set(forbidden_ids)
    assert not bad, f"val/test items in train list: {sorted(bad)[:5]}"


def find_data_root(cands):
    for c in cands:
        if c and (Path(c) / "data/split_manifest_v1.json").exists():
            return Path(c)
    raise FileNotFoundError(f"no data root with data/split_manifest_v1.json among {cands}")


class Real:
    """Preloaded (prepped uint8 [64,w]) images + mapped text."""
    def __init__(self, name):
        self.name = name; self.imgs = []; self.texts = []; self.paths = []; self.skipped = 0

    def add(self, path, im, text, A):
        t = map_text(text, A)
        if t is None:
            self.skipped += 1; return
        a = (prep_pil(im) * 255).round().astype(np.uint8)
        self.imgs.append(a); self.texts.append(t); self.paths.append(str(path))

    def __len__(self):
        return len(self.imgs)


def load_scads(root, split, A, limit=None):
    man = json.load(open(root / "data/split_manifest_v1.json"))
    r = Real(f"scads_{split}")
    for row in man["lines"][split][:limit]:
        p = root / "data/scads/images/lines" / Path(row["image"]).name
        r.add(row["id"] if split != "train" else p, Image.open(p), row["text"], A)
        r.paths[-1] = row["id"]
    return r


def load_fhswf(root, A, limit_per_shard=None):
    r = Real("fhswf")
    for i in range(8):
        f = root / f"data/fhswf_{i}.parquet"
        if not f.exists():
            continue
        for k, row in enumerate(pq.read_table(f).to_pylist()[:limit_per_shard]):
            if row["text"]:
                r.add(f"{f.name}#{k}", Image.open(io.BytesIO(row["image"]["bytes"])), row["text"], A)
    return r


def dhsd_base(root):
    return next((root / "data/dhsd").iterdir())


def load_dhsd_train(root, A, limit=None):
    base = dhsd_base(root); r = Real("dhsd")
    for row in list(csv.DictReader(open(base / "train.csv", encoding="utf-8")))[:limit]:
        im = Image.open(base / row["file_name"])
        r.add(base.name + "/" + row["file_name"], im, row["text"], A)
    return r


def synth_texts(root, A, scads_train, extra, banned):
    """Texts for synthetic lines: wikipedia lines + unique ScaDS *train* transcripts (+ fhswf/DHSD train transcripts)."""
    out, seen = [], set(banned)
    wiki = root / "data/german_wikipedia_lines.txt"
    srcs = []
    if wiki.exists():
        srcs += [l.rstrip("\n") for l in open(wiki, encoding="utf-8")]
    srcs += list(scads_train) + list(extra)
    for t in srcs:
        m = map_text(t, A)
        if m is None or m in seen or len(m) < 2:
            continue
        seen.add(m)
        # long wiki lines -> chunks of <= 70 chars at word boundaries
        while len(m) > 70:
            cut = m.rfind(" ", 20, 70)
            cut = cut if cut > 0 else 70
            out.append(m[:cut].strip()); m = m[cut:].strip()
        if len(m) >= 2:
            out.append(m)
    return out


class MixDataset(torch.utils.data.Dataset):
    # v4: synth (font+stroke) cut from 30% to 10%; the 20% goes to real ScaDS/fhswf/DHSD.
    PROPS = dict(scads=0.55, fhswf=0.20, dhsd=0.15, font=0.05, stroke=0.05)

    def __init__(self, scads, fhswf, dhsd, texts, fonts, epoch_size=12000, seed=0, props=None):
        self.src = {"scads": scads, "fhswf": fhswf, "dhsd": dhsd}
        self.texts, self.fonts = texts, fonts
        props = dict(props or self.PROPS)
        # If DHSD is empty, give its share to ScaDS and fhswf (not font/stroke).
        if len(self.src.get("dhsd") or []) == 0 and props.get("dhsd", 0) > 0:
            share = props["dhsd"]
            props["dhsd"] = 0.0
            base = props.get("scads", 0.0) + props.get("fhswf", 0.0)
            if base > 0:
                props["scads"] = props.get("scads", 0.0) + share * props.get("scads", 0.0) / base
                props["fhswf"] = props.get("fhswf", 0.0) + share * props.get("fhswf", 0.0) / base
            elif props.get("scads", 0.0) > 0:
                props["scads"] += share
            elif props.get("fhswf", 0.0) > 0:
                props["fhswf"] += share
            print("WARNING: DHSD empty; redistributed its", share, "share to ScaDS/fhswf ->",
                  {k: round(props[k], 4) for k in ("scads", "fhswf", "dhsd")}, flush=True)
        for k in ("scads", "fhswf", "dhsd"):
            if k in self.src and len(self.src[k]) == 0:
                props[k] = 0.0
        if not texts or not fonts:
            props["font"] = props["stroke"] = 0.0
        s = sum(props.values()); self.names = list(props); self.p = np.array([props[k] / s for k in self.names])
        self.epoch_size, self.seed, self.epoch = epoch_size, seed, 0
        self.fc = None

    def __len__(self):
        return self.epoch_size

    def counts(self):
        return {k: int(round(p * self.epoch_size)) for k, p in zip(self.names, self.p)}

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, self.epoch, i])
        if self.fc is None:
            self.fc = synth.FontCache(self.fonts)
        for _ in range(20):
            name = self.names[int(rng.choice(len(self.names), p=self.p))]
            if name in self.src:
                s = self.src[name]; j = int(rng.integers(len(s)))
                a = s.imgs[j].astype(np.float32) / 255; t = s.texts[j]
                a = augment(a, rng, 0.5 if name == "scads" else 0.8)
            else:
                t = self.texts[int(rng.integers(len(self.texts)))]
                a = synth.font_line(t, self.fonts, rng, self.fc) if name == "font" else synth.stroke_line(t, self.fonts, rng, self.fc)
                if a is None:
                    continue
                a = augment(a, rng, 1.0)
            if a.shape[1] // 4 < len(t) * 1.0 + 2:      # CTC feasibility (T >= L + repeats), skip squeezed samples
                continue
            return a, t, name
        raise RuntimeError("could not draw a valid sample")


def collate(batch, alphabet):
    idx = {c: i + 1 for i, c in enumerate(alphabet)}
    arrs = [b[0] for b in batch]
    x, widths = pad_batch(arrs)
    tg = [torch.tensor([idx[c] for c in b[1]], dtype=torch.long) for b in batch]
    return dict(x=torch.from_numpy(x), t_len=torch.tensor([len(t) for t in tg]), targets=torch.cat(tg),
                frames=torch.tensor([(w + 3) // 4 for w in widths]), texts=[b[1] for b in batch], src=[b[2] for b in batch])
