# v6 continue-from-v5 — rejected

Kernel `windwerfer/handwriter-texo-v6-continue-v5`, COMPLETE. Continued from
v5-best with the same mix (`--color-strokes --color-mix 0.70
--human-image-prob 0.40 --eval-plain-images`), a fresh cosine LR peaked at
1.5e-5 (warmup 300), and 5 epochs (6.94 h training, 92.3 min/epoch). Requested
P100; the session actually ran on **2× Tesla T4**.

Valid subset still improved slightly (exact 73.05% → 73.8% → 75.4% → 75.65% →
75.65%; best epoch 4 by CER). Full valid greedy 73.96% (11,592 / 15,674), a
hair below v5's 73.98%. Official test **regressed** on all three input domains,
so v6 is **not shipped**. v5 remains the default.

| model | input | CER | TER | exact | exact / 7644 |
|---|---|---|---|---|---|
| v5 best (kept) | colour InkML | 6.95% | 5.16% | **63.91%** | 4,885 |
| v5 best | greyscale InkML | 6.92% | 5.18% | **63.80%** | 4,877 |
| v5 best | deepcopy photos | 6.96% | 5.21% | **63.72%** | 4,871 |
| v6 (rejected) | colour InkML | 7.08% | 5.25% | 63.64% | 4,865 |
| v6 (rejected) | greyscale InkML | 7.10% | 5.25% | 63.78% | 4,875 |
| v6 (rejected) | deepcopy photos | 7.16% | 5.36% | 63.23% | 4,833 |

Greedy is 0.3–0.5 points lower, same pattern as v5. Checkpoints stay local
and gitignored. Predictions: `run/predictions_{finetuned,grey_ink,deepcopy}_beam{1,4}.csv`.
