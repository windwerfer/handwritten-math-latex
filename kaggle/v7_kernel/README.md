# v7: hard-case oversampling from v5-best

v6 (plain continue, 5 epochs, lr 1.5e-5) was rejected: official-test beam 4
regressed on colour, grey InkML and deepcopy photos. v5 stays the shipped
default. v7 continues from v5-best with the same mix, but oversamples human
train samples that v5best already gets wrong.

## Mining (train split only)

After packing inks, the kernel runs `scripts/mine_hard_cases.py` on the official
**train** parquet + packed train InkML (deterministic colour `render_eval`,
greedy). Valid and test are never mined. The CSV (`hard_train.csv`) is kept in
the kernel output. Weights: CER>0 → 3×, exact / unmined → 1.0 (floor 1.0).
Each training epoch still has 229,864 human draws (with replacement, weighted)
plus the usual 1:1 synthetic draw, so the step count is unchanged.

## Schedule

v6 overfit slightly (valid rose, test fell), so v7 is more conservative:
peak **lr 1e-5**, warmup 300, **3 epochs**, training cap 5.0 h, 0.35 h reserved
for colour + grey + deepcopy evals, whole-session cap 8 h including mining
(~45 min for 229,864 greedy train decodes). ONNX is skipped.

P100 is requested in metadata; Kaggle CLI 2.2.5 marks NvidiaTeslaP100 as
retired and may fall back to T4 (v6 requested P100 and landed on 2× T4).
The first `nvidia-smi -L` line of the log is authoritative.
