import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hw.data import MixSampler, load_hard_weights, weight_from_cer  # noqa: E402
from hw.metrics import sample_cer, scores  # noqa: E402


def test_weight_from_cer():
    assert weight_from_cer(None) == 1.0
    assert weight_from_cer(float("nan")) == 1.0
    assert weight_from_cer(0.0) == 1.0
    assert weight_from_cer(0.2) == 3.0
    assert weight_from_cer(0.2, hard_mult=5) == 5.0
    assert weight_from_cer(0.0, floor=2.0) == 2.0
    assert weight_from_cer(None, floor=2.0) == 2.0
    assert weight_from_cer(0.2, floor=4.0) == 4.0


def test_load_hard_weights(tmp_path):
    p = tmp_path / "h.csv"
    p.write_text("sample_id,cer,exact_match,gt,pred\na,0.0,True,x,x\nb,0.5,False,x,y\n")
    w = load_hard_weights(p, ["b", "zzz", "a"])
    assert w.tolist() == [3.0, 1.0, 1.0]
    assert load_hard_weights(p, ["a"], floor=2.0).tolist() == [2.0]


def test_sample_cer_matches_corpus():
    p, r = ["x + y", "a"], ["x+z", "a"]
    per = [sample_cer(a, b) for a, b in zip(p, r)]
    assert per[1] == (0.0, True) and per[0][0] > 0 and not per[0][1]
    assert scores(p, r)["exact_match"] == 0.5


def test_mixsampler_oversamples_hard():
    n_h, n_s = 100, 100
    ds = SimpleNamespace(n_h=n_h, n_s=n_s)
    w = np.ones(n_h); w[:20] = 3.0
    s = MixSampler(ds, synth_ratio=1.0, seed=0, human_weights=w)
    assert len(s) == n_h + n_s
    hard = easy = 0
    for _ in range(20):
        idx = np.array(list(s))
        assert len(idx) == len(s)
        hum = idx[idx < n_h]
        assert len(hum) == n_h  # n_h draws with replacement
        syn = idx[idx >= n_h]
        assert len(set(syn.tolist())) == len(syn)  # synth still without replacement
        hard += int((hum < 20).sum()); easy += int((hum >= 20).sum())
    ratio = (hard / 20) / (easy / 80)  # per-index frequency, hard vs easy
    assert 2.6 < ratio < 3.4


def test_mixsampler_default_unchanged_and_validation():
    ds = SimpleNamespace(n_h=10, n_s=5)
    idx = list(MixSampler(ds, 1.0, 0))
    assert sorted(i for i in idx if i < 10) == list(range(10))
    with pytest.raises(ValueError):
        MixSampler(ds, 1.0, 0, human_weights=np.ones(9))


def test_mining_refuses_non_train(tmp_path):
    import mine_hard_cases as m
    for bad in ["test", "valid", "val", "validation", "train_test", "TEST"]:
        with pytest.raises(SystemExit):
            m.check_split_name(bad)
    m.check_split_name("train")
    for name in ["test-0.parquet", "valid-0.parquet", "val-0.parquet"]:
        with pytest.raises(SystemExit):
            m.check_parquets([tmp_path / name])
