"""Golden fixtures for the xnotes Android math-recognition port (pure-JVM unit tests).

Builds a few SYNTHETIC inks (no MathWriting data), renders them with hw.ink.render_eval(color=True),
preprocesses with hw.data.preprocess(color=True), runs the fp16 ONNX greedy decode, and writes:
  <name>.ink.json     strokes [[x,y],...] in drawing order (float32-exact decimals)
  <name>.png          rendered RGB image
  <name>.tensor.f32.gz gzip of little-endian float32 CHW [3,384,384]
  <name>.json         {shape, W, H, ids, latex, texo}
  tokenizer_cases.json  [{ids, texo, latex}] via tok.decode(skip_special_tokens=True) + from_texo
Synthetic data: CC0.

usage: .venv/bin/python tools/golden_for_android.py --out <dir> [--model /workspace/xnotes-model/v5-colour]
"""
import argparse, gzip, json, math, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hw.ink import render_eval  # noqa: E402
from hw.data import preprocess  # noqa: E402
from hw.latex_tok import from_texo, CANON_TO_TEXO  # noqa: E402


def f32(a):
    return np.asarray(a, np.float32)


def circle(cx, cy, r, n=36, a0=0.0, a1=2 * math.pi):
    return [(cx + r * math.cos(a0 + (a1 - a0) * i / n), cy + r * math.sin(a0 + (a1 - a0) * i / n)) for i in range(n + 1)]


def inks():
    d = {}
    d["line_h"] = [[(0, 0), (40, 0), (100, 2)]]
    d["diag_curve"] = [[(0, 0), (30, 25), (60, 50), (100, 100)],
                       [(10 + 80 * i / 30, 60 + 25 * math.sin(i / 30 * 2 * math.pi)) for i in range(31)]]
    d["dot"] = [[(5.5, 7.25)]]
    d["dot_and_line"] = [[(0, 0)], [(10, 10), (60, 14), (90, 40)], [(50.5, 50.5)]]
    # formula-like: "x^2 + 1" built from strokes, fractional coords, non-zero offset
    x = [[(0, 20), (20, 60)], [(20, 20), (0, 60)]]
    two = [circle(34, 14, 7, 12, math.pi, 2.2 * math.pi) + [(27, 30), (42, 30)]]
    plus = [[(60, 45), (80, 45)], [(70, 35), (70, 55)]]
    one = [[(100, 40), (104, 36), (104, 62)]]
    d["formula_x2_plus_1"] = [[(px + 1234.375, py - 77.125) for px, py in s] for s in x + two + plus + one]
    d["wide"] = [[(0, 5), (900, 6)], [(100, 0), (110, 12), (130, 2), (400, 10)]]
    d["tall"] = [[(0, 0), (4, 300)], [(-3, 100), (20, 105), (2, 400.5)], [(1, 500), (0, 520)]]
    rng = np.random.default_rng(7)  # long strokes: exercises numpy pairwise sums (> 8 / > 128 points) and many AA directions
    def walk(n, step):
        a = np.cumsum(rng.normal(0, step, (n, 2)), 0) + rng.normal(0, 1, 2) * 20
        return [(round(float(x), 3), round(float(y), 3)) for x, y in a]
    d["scribble"] = [walk(300, 3.0), walk(150, 2.0), walk(9, 5.0), walk(2, 9.0)]
    d["tiny"] = [[(0.0, 0.0), (0.4, 0.2), (0.1, 0.9)]]
    d["circle_offset"] = [[(px + 1e5, py - 5e4) for px, py in circle(0, 0, 50)]]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="/workspace/xnotes-model/v5-colour")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    mdl = Path(a.model)
    import onnxruntime as ort
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(mdl / "tokenizer.json"))
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    enc = ort.InferenceSession(str(mdl / "encoder_fp16.onnx"), so, providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(str(mdl / "decoder_fp16.onnx"), so, providers=["CPUExecutionProvider"])

    def greedy(px, max_len=256):
        h = enc.run(None, {"pixel_values": px})[0]
        ids = np.zeros((1, 1), np.int64)
        for _ in range(max_len - 1):
            lg = dec.run(None, {"input_ids": ids, "encoder_hidden_states": h})[0]
            n = int(lg[0, -1].argmax())
            ids = np.concatenate([ids, [[n]]], 1)
            if n == 2:
                break
        return [int(i) for i in ids[0]]

    def texo_of(ids):
        return tok.decode(ids, skip_special_tokens=True)

    real_ids = []
    for name, raw in inks().items():
        strokes = [f32(s) for s in raw]
        (out / f"{name}.ink.json").write_text(json.dumps([[[float(x), float(y)] for x, y in s] for s in strokes]))
        img = render_eval(strokes, color=True)
        img.save(out / f"{name}.png", optimize=True)
        t = preprocess(img, 384, color=True).numpy().astype("<f4")
        (out / f"{name}.tensor.f32.gz").write_bytes(gzip.compress(t.tobytes(), 9, mtime=0))
        ids = greedy(t[None])
        texo = texo_of(ids)
        real_ids.append(ids)
        (out / f"{name}.json").write_text(json.dumps(
            {"shape": list(t.shape), "W": img.width, "H": img.height, "ids": ids, "texo": texo, "latex": from_texo(texo)}))
        print(name, img.size, ids[:12], from_texo(texo))

    # tokenizer cases: real outputs + hand-picked sequences
    vocab = tok.get_vocab()
    def ids_of(s):
        return [0] + [vocab.get(t, 3) for t in s.split()] + [2]
    hand = [
        r"x ^ { 2 } + y ^ { 2 } = 1",
        r"\infin", r"a \rarr b \Rarr c \larr d \Harr e \harr f \empty \dag",
        r"\begin{array} { c c } 1 & 0 \\ 0 & 1 \end{array}",
        r"\lim _ { x \rarr 0 } \frac { \sin x } { x } = 1",
        r"s i n ( x ) + c o s x",
        r"x ' + y ' '", r"f ' ( x )",
        r"\operatorname { t a n h } x + \operatorname { i n f } _ { x } f",
        r"\mathrm { d } x \text { a b }", r"a _ b ^ c + a _ \alpha ^ \beta",
        r"\ge \le \ne \to \implies \iff", r"\left ( x \right ) \quad y",
        r"\sum _ { i = 1 } ^ { n } i = \frac { n ( n + 1 ) } { 2 }",
        r"\ldots", r"\int _ 0 ^ \infin e ^ { - x } d x",
        r"x ^ { \prime } ^ { \prime }", r"\begin{array} { l r } a \end{array}",
        r"\sqrt { x } + \sqrt [ 3 ] { y }", r"\unknownfoo x",
    ]
    cases = []
    for ids in real_ids + [ids_of(h) for h in hand]:
        texo = texo_of(ids)
        cases.append({"ids": ids, "texo": texo, "latex": from_texo(texo)})
    # one with specials in the middle
    ids = [0, 1, vocab["x"], 2, vocab["y"]]
    cases.append({"ids": ids, "texo": texo_of(ids), "latex": from_texo(texo_of(ids))})
    (out / "tokenizer_cases.json").write_text(json.dumps(cases, indent=0))
    (out / "README.md").write_text(
        "Synthetic golden fixtures for com.xnotes.mathrec tests (CC0). Generated by\n"
        "handwriter/tools/golden_for_android.py (cv2 %s, PIL, fp16 ONNX greedy). Do not edit by hand.\n"
        "Files per case: .ink.json, .png (render_eval colour), .tensor.f32.gz (gzip, LE float32 CHW 3x384x384),\n"
        ".json (ids/texo/latex); tokenizer_cases.json.\n" % __import__("cv2").__version__)


if __name__ == "__main__":
    main()
