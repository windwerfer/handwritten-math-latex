# v7 hard-case oversampling from v5-best — rejected

Kernel `windwerfer/handwriter-texo-v7-hard-cases` version 1, COMPLETE
(pushed 09:59, finished ~15:23 Europe/Berlin on 29 Nov 2026). Requested
P100; the session actually ran on **2× Tesla T4**.

Continued from v5-best with the same mix (`--color-strokes --color-mix 0.70
--human-image-prob 0.40 --eval-plain-images`). Phase 1 mined greedy CER on
the official **train** split only (229,864 colour InkML renders; never
valid/test). Phase 2 trained 3 epochs at lr 1e-5 (warmup 300), hard-case
weights CER>0 → 3×, exact/unmined → 1.0 (floor 1.0). Training 4.36 h
(5.00 h cap, 87.2 min/epoch). Whole session 5.39 h including packing,
mining (~38 min) and evals. ONNX skipped.

Mining found only **11,389 / 229,864** train samples with CER>0 (4.95%;
218,475 exact). Mean sampling weight 1.099, so the 3× rule concentrated
about 13.5% of human draws on ~5% of the data. The 19 MB `hard_train.csv`
is kept only in `results/kaggle_v7_tmp/` (not committed); counts are in
`HARD_CASES.md`.

Valid subset (n=2,000, greedy) went 73.2% → 75.0% → 75.0% (best epoch 1
by CER). Full valid greedy **73.27%** (11,484 / 15,674), below v5's
73.98%. Official test **regressed** on all three input domains, more than
v6 did, so v7 is **not shipped**. v5 remains the default.

| model | input | CER | TER | exact | exact / 7644 |
|---|---|---|---|---|---|
| v5 best (kept) | colour InkML | 6.95% | 5.16% | **63.91%** | 4,885 |
| v5 best | greyscale InkML | 6.92% | 5.18% | **63.80%** | 4,877 |
| v5 best | deepcopy photos | 6.96% | 5.21% | **63.72%** | 4,871 |
| v7 (rejected) | colour InkML | 7.18% | 5.39% | 62.51% | 4,778 |
| v7 (rejected) | greyscale InkML | 7.19% | 5.39% | 62.27% | 4,760 |
| v7 (rejected) | deepcopy photos | 7.29% | 5.49% | 62.09% | 4,746 |

Greedy is a little lower, same pattern as v5/v6. Checkpoints stay local
and gitignored. Predictions: `run/predictions_{finetuned,grey_ink,deepcopy}_beam{1,4}.csv`.
