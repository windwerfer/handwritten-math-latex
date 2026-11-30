# Lessons learned

We stopped at **v5** as the shipped default. Two further fine-tunes on the
same MathWriting data — v6 (plain continue) and v7 (hard-case oversampling)
— both **regressed** on the official test set in every input domain. The
practical ceiling of this recipe (Texo 20M, MathWriting human + synthetic,
colour/grey/photo mix) is about **64% exact match** on the 7,644 official
test formulas. Closing more of the gap needs a different signal: a teacher
(TexTeller distillation), a label-noise audit of the residual errors, or
new data — not another continue-FT run from v5-best.

A new checkpoint is kept only if official-test beam 4 is at least as good
as v5 on **all three** input types (colour InkML, greyscale InkML, and
deepcopy photos). That rule is why v6 and v7 were rejected even when a
2,000-sample valid subset still looked fine.

Sources: `results/kaggle_v5/compare/SUMMARY.md`,
`results/kaggle_v6/SUMMARY.md`, `results/kaggle_v7/SUMMARY.md`,
`results/kaggle_v4/compare/SUMMARY.md`, `results/decode_v2/SUMMARY.md`,
`results/decode_v3/SUMMARY.md`, `results/competitors/RESULTS.md`,
`README.md`, and `TODO.md`. All official-test figures below use
`hw/normalize.py`, beam 4, `length_penalty=0.0`, unless noted.

## The shipped model (v5)

v5 is a single 20M Texo fine-tune that reads both stroke input and
photos/scans. It continues from v4-best with `--color-strokes --color-mix
0.70 --human-image-prob 0.40`. A 1:1 human/synthetic epoch is about 56%
colour ink, 24% grey ink, and 20% official raster images. It trained 4 of
10 planned epochs on one Kaggle Tesla T4 (5.69 h of training, 95.4
min/epoch) and was still improving on the valid subset (68.5% → 72.3% →
75.0% → 76.0% exact, n=2,000). Full valid greedy: **73.98%** (11,595 /
15,674).

Official test (7,644, beam 4):

| input | exact | CER | TER | exact / 7644 |
|---|---|---|---|---|
| colour InkML | **63.91%** | 6.95% | 5.16% | 4,885 |
| greyscale InkML | 63.80% | **6.92%** | 5.18% | 4,877 |
| deepcopy photos | 63.72% | 6.96% | 5.21% | 4,871 |

That is a near-tie with colour-only v4 on strokes (−6 exact; CER slightly
better), the best greyscale InkML score, and a recovery of photos from
v4's 25.30% collapse (and +1.17 exact vs v3 on photos). All three
protocols meet the ink2latex 10%-fewer-errors target (≥63.3% exact, TER ≤
5.56%). Ship size: ONNX fp16 **40.2 MB** (100% identical to PyTorch on 200
colour and 200 photo samples) or fp16 encoder + int8 decoder **34.6 MB**
(95.5% / 97.0% identical).

We stop here because more epochs and hard-case oversampling on the same
data both made official-test exact match *worse*, not better.

## Version history (v1–v7)

Official MathWriting test, 7,644 formulas. Early rows use the domain that
run was trained and published on (deepcopy photos for v1–v3; colour InkML
for v4). v5–v7 report all three domains. Verdict is against the
then-current best on the domains that matter for shipping.

| ver | what changed | key official-test numbers (beam 4, lp 0 unless noted) | verdict |
|---|---|---|---|
| zero-shot | Texo / FormulaNet, no MathWriting fine-tune | greedy: 10.9% exact, 38.4% CER, 28.9% TER (photos) | baseline |
| v1 | 5k-image subset, 5 epochs | greedy: 32.5% exact, 17.8% CER, 13.5% TER | kept as a first smoke, superseded |
| v2 | full 229,864 human train; 2× T4; OOM in epoch 3; best = epoch 2 | greedy 56.9%; beam 4 lp 0: **57.8%** / 8.60% / 6.58% | kept; length_penalty 0.0 became the default (10 more exact than HF's 1.0) |
| v3 | from v2-best; 1:1 human + synthetic; stroke-level aug; 6 epochs, best = epoch 4 | photos **62.55%** / 7.39% / 5.49% (4,781); grey InkML 62.95% / 7.25% / 5.44% | kept (then the photo + grey default). Averaging best+last did not help. Brace-constrained decoding had not helped on v2. |
| v4 | stroke colour (R=time, G=direction, B=ink); 3 of 10 epochs, still improving | colour **63.98%** / 6.98% / 5.15% (4,891); grey InkML 63.51% / 7.19% / 5.32%; **photos 25.30%** / 46.44% / 43.94% | colour-stroke specialist only. **Do not ship for photos.** Motivated the v5 mix. |
| **v5** | from v4-best; colour 70% / grey ink 30% of ink renders; 40% of human samples use official rasters; 4 of 10 epochs | colour 63.91% / 6.95% / 5.16%; grey **63.80%** / 6.92% / 5.18%; photos **63.72%** / 6.96% / 5.21%; full valid greedy 73.98% | **shipped default.** One model for strokes and photos. |
| v6 | plain continue from v5-best; same mix; fresh cosine lr 1.5e-5, warmup 300, 5 epochs (6.94 h, 92.3 min/epoch); 2× T4 | colour 63.64% / 7.08% / 5.25%; grey 63.78% / 7.10% / 5.25%; photos 63.23% / 7.16% / 5.36%; full valid greedy 73.96% | **rejected** (test fell on all three; photos the most). Details: `results/kaggle_v6/SUMMARY.md`. |
| v7 | from v5-best; same mix; mine greedy CER on official **train** only; oversample CER>0 at 3× (floor 1.0); lr 1e-5, 3 epochs (4.36 h, 87.2 min/epoch); 2× T4 | colour 62.51% / 7.18% / 5.39%; grey 62.27% / 7.19% / 5.39%; photos 62.09% / 7.29% / 5.49%; full valid greedy 73.27% | **rejected** (larger regression than v6). Details: `results/kaggle_v7/SUMMARY.md`. |

## Failed attempts after v5

### v6 — plain continue

**Tried.** Valid was still rising at v5 epoch 3, so v6 continued from
v5-best with the same mix and a *fresh* cosine (v5's last logged LR was
~4e-12 after a budget-fitted cosine; a new `train.py` process does not
reload the optimiser). Peak 1.5e-5 (half of v5's 3e-5), warmup 300, 5
epochs, 8.30 h training cap, 0.35 h eval reserve.

**Result.** Valid subset still improved (73.05% → 73.8% → 75.4% → 75.65%
→ 75.65%; best epoch 4 by CER). Full valid greedy was a hair *below* v5
(73.96% vs 73.98%). Official-test beam 4 fell on every domain: colour
−0.27 exact (4,885 → 4,865), grey −0.02 (4,877 → 4,875), photos **−0.49**
(4,871 → 4,833).

**Likely reason.** The 2,000-sample valid subset overstated headroom.
Further epochs on the same MathWriting mix overfit slightly (train/valid
looked healthy; the held-out official test did not). A lower-but-still
standard continue-FT LR was not enough to prevent it.

### v7 — hard-case oversampling

**Tried.** After v6, the next idea was to spend more of each epoch on
formulas v5 already gets wrong, with a more conservative schedule so as
not to repeat the overfit. Phase 1 ran v5-best greedy on all 229,864
official **train** inks (colour, deterministic; ~38 min). Valid and test
were never mined. Phase 2 continued from v5-best with CER>0 humans
weighted 3× and exact/unmined at 1.0; epoch length unchanged; synthetic
stayed uniform; lr 1e-5, warmup 300, 3 epochs, 5.00 h train cap, 8 h
session cap.

**Result.** Only **11,389 / 229,864** train samples had CER>0 (4.95%;
218,475 exact; mean weight 1.099). The 3× rule therefore put about 13.5%
of human draws on 5% of the data. Valid(2000) went 73.2% → 75.0% → 75.0%.
Full valid greedy fell to **73.27%** (11,484 / 15,674). Official-test beam
4 fell further than v6: colour **62.51%** (4,778, −107 vs v5), grey
**62.27%** (4,760, −117), photos **62.09%** (4,746, −125).

**Likely reason.** v5 already matches 95% of official train labels under
greedy colour decode. The remaining 5% is a thin, risky slice: many are
small residual errors (median hard CER 0.091), and 84 have CER > 1, which
is a hint of label noise or pathological targets. Upsampling that slice
for three epochs looks like memorisation of noise rather than a better
decision boundary. The small valid subset again failed to flag the
damage.

Counts: `results/kaggle_v7/HARD_CASES.md`. The 19 MB mining CSV is only
in `results/kaggle_v7_tmp/` (not in git).

## Earlier lessons

**Stroke colour works.** Encoding writing order as red (normalised
arc-length time), pen direction as green, and ink as blue — Texo's stem
is already 3-channel — gained about **+1 exact point** on the same inks
(v3 grey InkML 62.95% → v4 colour 63.98%; fairest stroke-to-stroke
comparison +1.03 exact, 4,812 → 4,891). Blue is kept dark so a
greyscale-pretrained stem still sees a stroke. Details and channel
figures: `README.md` and `results/v4_stroke_colour_samples/`.

**A colour specialist can collapse on photos.** v4 stayed strong on
*greyscale InkML* (63.51%, only −0.47 vs its colour score). It collapsed
on official deepcopy rasters to **25.30%** exact (46.44% CER): the model
read image texture as stroke time/direction and inserted dots and stray
letters. A mixed follow-up therefore needed real raster images
(`--human-image-prob > 0`), not only grey ink (`--color-mix < 1`). v5
proved that mix can recover photos (63.72%) without giving up strokes.

**Keep one model if it ties the specialist.** v5 is 6 exact formulas
behind v4 on colour and clearly better on grey ink and photos. Shipping
v4 for strokes and v5 for photos would have been a two-model story for a
statistical tie. v4 remains on disk as a colour-only specialist if that
is ever needed.

**Decoding.** `length_penalty=0.0` (raw log-prob sum) beat Hugging Face's
1.0 by 10 exact formulas on v2 (4,419 vs 4,409) because the penalty
rewarded over-structuring (`Hz` → `H_{z}`). On v3 the two penalties are
a tie on exact (4,781 vs 4,782) and 0.0 is slightly better on CER/TER, so
it stayed the default. Brace/grammar-constrained decoding changed no v2
beam-4 output. Averaging v3's best and last checkpoints gave no gain
(only two snapshots; a later EMA is still untried).

**ONNX.** For v5, fp16 is the safe on-device default (~40 MB, identical
to PyTorch on the 200-sample colour and photo checks). The fp16 encoder +
int8 decoder is the smaller option (~35 MB). Full int8 is ~20.5 MB, ~88%
identical, and slower on CPU. v3 and v4 were also exported and checked;
graphs are gitignored. There is no quality reason to prefer a later
rejected PyTorch run for export.

**Competitors.** Our re-score of ink2latex r3 beam 5 on the same 7,644
labels is **59.2% exact / 8.28% CER / 6.18% TER** (9.8M, 19–35 MB,
stroke-native, also NC). v5 beats that on all three metrics and meets the
“10% fewer errors than ink2latex” exact/TER targets. TexTeller 3 (int8
greedy, **n=1,000** not the full test) scored **74.5% / 7.25% / 4.75%**
at ~300M and 318 MB, far outside the 35–50 MB budget. Its handwritten
mix “includes all test sets,” so that exact match is likely inflated; we
did not measure overlap with MathWriting test. Beating TexTeller is a
different project than beating ink2latex. Details:
`results/competitors/RESULTS.md`.

## Infrastructure lessons

- **Kaggle T4 queue bug.** A version can sit `QUEUED` indefinitely after a
  quota reset. If it is still queued after about 20 minutes, **delete the
  kernel and push once more**. Do not push a second version on top of a
  queued one (that can fill both of the two allowed GPU sessions). Never
  push again while a version is queued or running. Don't stop a running
  job just to switch GPUs.
- **P100 is retired.** kaggle CLI 2.2.5 accepts `--accelerator
  NvidiaTeslaP100` and `machine_shape: NvidiaTeslaP100`, but warns and
  the session runs on the default GPU (NvidiaTeslaT4). v6 and v7 both
  requested P100 and landed on **2× Tesla T4**. The first `nvidia-smi -L`
  line of the log is authoritative.
- **Watch the run from the box CLI, not the session-status API.**
  `GetKernelSessionStatus` returned HTTP 404 during an earlier watch
  routine, while these work on the box:

      kaggle kernels list --mine
      kaggle kernels status windwerfer/handwriter-texo-v7-hard-cases
      kaggle kernels status windwerfer/handwriter-texo-v7-hard-cases/1
      kaggle kernels logs windwerfer/handwriter-texo-v7-hard-cases
      kaggle kernels logs windwerfer/handwriter-texo-v7-hard-cases -f

  Quota: `kaggle quota --format json`. Weekly cap is about 30 GPU-h,
  reset Saturday 01:00 Europe/Berlin, max 2 sessions, 12 h session cap.
- **The 2,000-sample valid subset is misleading.** It kept rising in v5
  (and looked fine in v6/v7) while full valid and official test did not
  follow. Always decide keep/reject on **full official test**, all three
  input types, plus full valid if it was measured. v2's host-RAM OOM in
  epoch 3 is already fixed (one contiguous image buffer, at most two
  short-lived eval workers).

## Still untried

These are the remaining roadmap items, with a short reading of how they
look after v6/v7. Gain figures in `TODO.md` were written before those
runs and should not be treated as measurements.

- **TexTeller 3 distillation** (TODO #5). Still the most plausible
  quality jump that stays inside a 20M / ~40 MB student. TexTeller's
  weights are labelled Apache-2.0; MathWriting remains the limiting (NC)
  licence. Caution: the teacher may have seen official test formulas, so
  distillation has to be designed to avoid leaking the test set (train
  or unlabelled ink only, never mine or distill on valid/test, and
  always score the student on our fixed official test). Soft targets on
  synthetic/unlabelled ink are more attractive than another v5-best
  continue.
- **Label-noise audit of the 11,389 hard train cases.** Cheap, no GPU
  required to start. Many of these may be ambiguous labels, KaTeX
  variants our normaliser does not collapse, or a handful of pathological
  CER>1 rows. Cleaning or down-weighting noise is the opposite of v7's
  3× upsampling and is a better first use of that list.
- **New data** (TODO #8: arXiv/Wikipedia formulas composed from
  MathWriting symbol strokes, or other handwriting sources). After two
  failed continues on the same corpus, *more of the same labels* is a
  weak bet; new formulas or a broader synthetic mix is the data-side
  counterpart of distillation.
- **A slightly bigger model within ~50 MB fp16** (TODO #7, ~25M: wider
  decoder or higher input resolution). Might add a little, but the v6/v7
  plateau looks more like a data/objective limit than an obvious capacity
  limit of the 20M student. Lower priority than teacher or data.
- **A real stroke encoder fused with the image encoder** (TODO #9, shared
  decoder so images-only still works). Still interesting for a pen app,
  and ink2latex shows a small stroke-native model can be competitive —
  but it is several runs and does not by itself fix the MathWriting
  plateau. Not the next cheapest experiment.
- **EMA / more snapshot averaging** was suggested after averaging two v3
  checkpoints failed; it is a small add-on, not a new idea, and should
  ride along with a run that has another reason to exist.
