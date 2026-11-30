# v7 hard-case mining (official train only)

v5-best, greedy, deterministic colour InkML `render_eval`, official train
parquet + packed train inks. Valid and test were never mined. Full CSV
(`hard_train.csv`, 19 MB) is only in `results/kaggle_v7_tmp/` and is not
in git.

| | |
|---|---|
| n (human train) | 229,864 |
| exact (CER = 0) | 218,475 (95.05%) |
| hard (CER > 0) | **11,389 (4.95%)** |
| mean CER (all / hard only) | 0.0087 / 0.175 |
| median CER (hard only) | 0.091 |
| p95 CER (all) | 0.0 |
| max CER | 14.12 |
| weight rule | CER>0 → 3.0, else 1.0 (floor 1.0) |
| mean weight | 1.099 |
| share of human draws on the hard 5% | 13.5% |

CER buckets among the 11,389 hard samples:

| CER | n |
|---|---|
| (0, 0.05] | 3,773 |
| (0.05, 0.10] | 2,349 |
| (0.10, 0.25] | 3,030 |
| (0.25, 0.50] | 1,490 |
| (0.50, 1.00] | 663 |
| (1.00, 2.00] | 55 |
| > 2 | 29 |

Most hard cases are small residual errors. 84 samples have CER > 1
(edit distance greater than the label length), which is a hint that some
of this 5% may be label noise or pathological targets rather than
ordinary hard handwriting. Epoch length was unchanged (229,864 human
draws with replacement + 229,864 synthetic). Synthetic samples stayed
uniform.
