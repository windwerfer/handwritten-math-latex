# TODO: improving the model

Goal: beat ink2latex by at least 10% relative on the full MathWriting test set
(target: >= 63.3% exact, TER <= 5.56%). Size budget: 35-40 MB, up to ~50 MB if clearly better.
Baseline v2 (beam 4, HF `length_penalty=1.0`): 57.7% exact, CER 8.73%, TER 6.66%. After step 2, recommended decode is beam 4 with `length_penalty=0.0`: 57.8% exact, CER 8.60%, TER 6.58% (see results/decode_v2/SUMMARY.md).
**Shipped default: v5** (one model for strokes and photos/scans, beam 4, `length_penalty=0.0`): colour InkML 63.91% exact (4,885 / 7,644), CER 6.95%, TER 5.16%; greyscale InkML 63.80% / 6.92% / 5.18%; deepcopy photos 63.72% / 6.96% / 5.21% (results/kaggle_v5/compare/SUMMARY.md). The ink2latex exact and TER targets are met on all three protocols. v4 remains a colour-stroke specialist (63.98% exact, 4,891) but must not be used on photos (25.30%).
We work down the list and keep a step only if it improves the full valid/test score.
Gains are rough estimates in exact-match points, not measurements.

| # | Step | Est. gain | Cost | Status |
|---|------|-----------|------|--------|
| 1 | v3: MathWriting synthetic data + stroke augmentation | measured **+4.7 exact** (beam 4 lp0: 57.8% → 62.55%; CER 8.60% → 7.39%, TER 6.58% → 5.49%) | 8.3 GPU-h (1× T4, 6 epochs, best epoch 4) | **done** |
| 2 | Decoding: length-normalised beam, brace/grammar-constrained decoding, checkpoint averaging (EMA/SWA) | v2: +0.13 exact (lp0 57.81% vs lp1 57.68%); v3: tie (lp0 62.55% / CER 7.39% / TER 5.49% vs lp1 62.56% / 7.43% / 5.56%); averaging v3 best+last: no gain (valid 71.6% vs 71.7%). Keep `length_penalty=0.0`; brace no-op on v2 | CPU only | **done** (v2 + v3) |
| 3 | Stroke info in the image: encode stroke order/direction/time as colour channels (cheap "strokes" without a new encoder) | measured **+1.03 exact** on colour InkML vs v3 on the same grey InkML (62.95% → 63.98%; CER 7.25% → 6.98%, TER 5.44% → 5.15%). v4 on grey InkML still 63.51%. v4 on deepcopy photos **collapses to 25.30%** (CER 46.44%). Stopped at 3 of 10 epochs and was still improving (valid subset EM 67.8% → 73.1% → 75.1%; full valid greedy 73.13%). | ~7 GPU-h kernel (5.25 h training, 1× T4, from v3best) | **done** (stroke model only; do not use on photos) |
| 4 | Mixed colour/grey training so one model reads images and strokes: continue from v4-best with colour InkML, grey InkML (`--color-mix 0.70`) and official raster images (`--human-image-prob 0.40`) | measured: photos recover from 25.30% to **63.72%** (beats v3 62.55% by +1.17); grey InkML **63.80%** (+0.29 vs v4); colour InkML 63.91% (near-tie with v4 63.98%, −6 exact, slightly better CER). Stopped at 4 of 10 epochs and was still improving (valid subset EM 68.5% → 72.3% → 75.0% → 76.0%; full valid greedy 73.98%). | 5.69 h training, 7.01 h cap (1× T4, from v4best) | **done** (shipped default) |
| 4b | Continue v5 from v5-best for more epochs (valid still rising at epoch 3) | measured **regression** (beam 4): colour 63.91% → 63.64%, grey 63.80% → 63.78%, photos 63.72% → 63.23%. Valid still rose slightly. | 6.94 h training, 5 epochs, lr 1.5e-5 (1× 2×T4 session) | **rejected** (results/kaggle_v6/SUMMARY.md); keep v5 |
| 5 | Distillation from TexTeller 3 (Apache-2.0 weights) as teacher: pseudo-labels + soft targets on synthetic/unlabelled ink (never valid/test; teacher may have seen official test sets) | +2 to +6 (estimate, not measured) | teacher inference + 1-2 runs | **next** (after v6/v7 plateau) |
| 6 | Hard cases: oversample human train samples that v5best already gets wrong (CER>0 at 3×, floor 1.0; mined on official train only). Continue from v5-best, lr 1e-5, 3 epochs. | measured **regression** (beam 4): colour 63.91% → 62.51%, grey 63.80% → 62.27%, photos 63.72% → 62.09%. Only 11,389 / 229,864 train samples were hard. Full valid greedy 73.27% vs v5 73.98%. | 4.36 h training, ~38 min mining, 2× T4 | **rejected** (results/kaggle_v7/SUMMARY.md); keep v5. A label-noise audit of those 11k cases is still open. |
| 7 | Bigger model within ~50 MB fp16 (~25M params: wider decoder / higher input resolution) | +1 to +3 | 1-2 runs | todo |
| 8 | More synthetic data: arXiv/Wikipedia formulas composed from MathWriting symbol strokes | +1 to +3 | data work + 1 run | todo |
| 9 | Real stroke encoder fused with the image encoder (shared decoder; images-only still works) | +2 to +5 | several runs | todo |
| 10 | Final: quantisation check (fp16 / fp16+int8), ONNX parity, release v-next weights on Hugging Face | keeps size | CPU | todo (v3, v4, and v5 ONNX already checked; fp16 40.2 MB exact match on colour and photos, fp16+int8 34.6 MB) |

Notes
- Gains overlap; they do not simply add up.
- Kaggle: ~30 GPU-h/week (resets Saturday 01:00 Europe/Berlin), max 2 sessions; one run per idea, smoke gate first. Do not start another MathWriting-only continue from v5-best; see docs/LESSONS_LEARNED.md.
- Official test set stays fixed; compare on full test with hw/normalize.py. Always state the input domain: deepcopy greyscale photos, greyscale InkML, or colour InkML (R=time, G=direction, B=ink). See results/v4_stroke_colour_samples/, results/kaggle_v4/compare/SUMMARY.md and results/kaggle_v5/compare/SUMMARY.md.
- Step 2 details: results/decode_v2/ and results/decode_v3/. Averaging only two adjacent epochs did not help; try EMA or more snapshots in a later run.
- Licence: TexTeller is Apache-2.0, so distilling from it is clean; NC data (MathWriting) stays the limiting licence.
