# text-htr-train: v1 fine-tune of de-htr-web-v2 (xnotes on-device German/English HTR)

Architecture is kept exactly (10,060,784 params, CTC, 111 chars + blank = 112 classes, € already in the alphabet).
`src/texthtr`: `model` (PyTorch twin of the shipped ONNX), `load_onnx_weights`, `render` (prep, black_h64 ink, .xnote line
splitter), `synth` (font + skeleton-stroke ink), `augment`, `data`, `train`, `evaluate`, `export`, `smoke`.

## Setup (CPU is enough for the smoke)
```
cd /workspace/text-htr-train
uv venv .venv --python 3.12
VIRTUAL_ENV=.venv uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
VIRTUAL_ENV=.venv uv pip install onnx onnxruntime pillow opencv-python-headless pyarrow numpy
```

## Smoke / checks
- `.venv/bin/python scripts/smoke_local.py` : ONNX->torch weight load on 8 ScaDS test lines (asserts <=1 decode mismatch, CER 0-20%) + 4 CPU training steps + ONNX export.
- `.venv/bin/python scripts/check_baseline_repro.py` : runs the *shipped ONNX* through our eval sets; must give ScaDS test 8.25%, OnHW 12.67%, Thomas 11.43%.
- `PYTHONPATH=src .venv/bin/python -m texthtr.smoke . 16` : bigger loader check.

## Train / eval
Local: `PYTHONPATH=src .venv/bin/python -m texthtr.train --data-root . --out out --time-budget-h 2.0`.
Kaggle (v1, internet kernel): large dataset uploads currently hang in Kaggle processing, so the kernel
downloads ScaDS (Zenodo 18301532), fhswf (HF `fhswf/german_handwriting`), DHSD (Zenodo 18743313),
de-htr-web-v2 (HF `naeyn/de-htr-web-v2`) and 12 OFL fonts (Google Fonts GitHub) at runtime. A tiny
private dataset `windwerfer/text-htr-v1-seed` carries the writer split manifest, Wikipedia text pool,
config, and `src.tar.gz`. Thomas/OnHW eval are skipped in-kernel and scored later on the box from the
exported ONNX. Push `kaggle/v1_kernel` (GPU, internet on, P100 requested) after the seed is ready.

Local dry run of the kernel script: `PYTHONPATH=src .venv/bin/python kaggle/v1_kernel/run.py --prepare-only --seed kaggle/stage/text-htr-v1-seed --cache . --out /tmp/text-htr-dry` then `--smoke-only` or `--max-steps 2 --limit 16 --no-final-eval`.

Kaggle (legacy bundle path, currently hung): `bash scripts/pack_kaggle_dataset.sh`, upload `kaggle/stage/text-htr-v1-data` as private dataset `windwerfer/text-htr-v1-data`
(`kaggle datasets create -p kaggle/stage/text-htr-v1-data --dir-mode zip`), then push `kaggle/v1_kernel`. `run.py` prints GPU list,
runs the smoke gate, trains under `--time-budget-h` (default 2.0; capped at 11.2h session reserve; 0.25h eval reserve), then evaluates
(ScaDS test, OnHW black_h64, Thomas) with `best.pt` and exports `dehtr2_ft_fp32.onnx` (+ int8 best effort; input `image`, output raw `logits`).
Outputs in /kaggle/working: best.pt, last.pt, onnx, predictions.jsonl, summary.json, smoke.json.

Recipe (v4): init from v2 ONNX, AdamW lr 1e-5 (head) / 1e-6 (CNN encoder) wd 1e-4, 100-step warmup + cosine,
CNN frozen for the first epoch, batch 32, fp16 AMP, DataParallel on >1 GPU, 12,000 samples/epoch, up to 15 epochs,
early stop patience 6 on full ScaDS val CER (epoch-0 = zero-shot init counts as the first best). Mix is 55% ScaDS /
20% fhswf / 15% DHSD / 5% font / 5% stroke (synth cut from 30% to 10%). Time budget 2.0h (0.25h eval reserve),
well under the 3h cap. White-padded batches use length-packed LSTMs. v3 (lr 1e-4, 30% synth, patience 3) early-stopped
at init because every epoch raised ScaDS val CER; there was no input/BN mismatch (BN is fused into the convs).

## Data mix (counted from disk)
| source | size | share of each batch (samples/epoch) |
|---|---|---|
| ScaDS train lines | 4675 (val 567, test 601; of 5843 line PNGs) | 45% (5400), light aug |
| fhswf | 10,854 rows (10,834 usable; 10 empty, 10 OOV-skipped) | 15% (1800) |
| DHSD train words | 4745 (test.csv 1194 eval only) | 10% (1200) |
| font synth | 12 OFL fonts; 20,938 label texts (826 wiki lines + ScaDS-train/fhswf/DHSD-train transcripts, deduped, val/test texts banned) | 15% (1800) |
| stroke synth | same texts; glyph skeleton -> elastic warp -> pen width 1.6-3.6px black ink, h64, uncapped width | 15% (1800) |

Wikipedia lines: only 826 were downloaded (HTTP 429 during fetch) so the label-text pool leans on real transcripts; rerun the fetch later to enlarge it.
Labels: NFC, typographic quotes/dashes/ellipsis -> ASCII, stray foreign accents stripped (é->e), lines with other OOV skipped; alphabet not extended.

## Held out
Thomas's note, OnHW, ScaDS val/test and DHSD test are never trained on (see LICENSES.md; `assert_clean` guard in `data.py`).
Seeds: training seed 0 (sample draws seeded per (seed, epoch, index)); OnHW protocol = `random.Random(0)`, 200 words/person with pad 59 and <=9 letters,
replaying the baseline's two earlier shuffles so the exact same 400 words are drawn; Thomas = fixed y-gap splitter (max(40, 2*median substantial stroke height)).
black_h64 renders uncapped width (ink height ~56 px in 64); only width > 1024 px gets squeezed. Inference is batch 1.
