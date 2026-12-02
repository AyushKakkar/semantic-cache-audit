import numpy as np
import pandas as pd

import stage4_eval

BUDGETS = {0.01, 0.05, 0.10}


def _fake_cos(a, b):
    # deterministic pseudo-cosine from the pair text: "<id>|<cos>" encoded in a
    return np.array([float(x.split("|")[1]) for x in a])


def _make(n, seed, with_type=False):
    rng = np.random.default_rng(seed)
    label = rng.integers(0, 2, n)
    cos = np.clip(0.72 + 0.25 * label * rng.random(n) + 0.05 * rng.random(n), 0, 0.999)
    df = pd.DataFrame({"a": [f"q{i}|{c:.6f}" for i, c in enumerate(cos)],
                       "b": [f"r{i}" for i in range(n)], "label": label})
    df["source"] = "fx"
    if with_type:
        types = ["number", "ctrl_reword", "word_sense", "role_swap", "antonym"]
        df["type"] = [types[i % len(types)] for i in range(n)]
    return df, cos


def _fixture(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    dev, dcos = _make(300, 1)
    dev["cos"] = dcos
    dev.to_parquet(d / "threshold_dev.parquet")
    _make(500, 2)[0].to_parquet(d / "test_qqp.parquet")
    _make(120, 3)[0].to_parquet(d / "test_paws.parquet")
    _make(90, 4, with_type=True)[0].to_parquet(d / "test_stage1.parquet")
    for name in ("qqp_train", "paws_train", "edits_all"):
        _make(60, 5)[0].to_parquet(d / f"{name}.parquet")
    return d, tmp_path / "res"


def test_eval_never_reads_test_for_thresholds(tmp_path, monkeypatch):
    data, out = _fixture(tmp_path)
    seen = []
    real = stage4_eval.choose_threshold

    def spy(scores, labels, budget, **kw):
        seen.append(len(scores))
        return real(scores, labels, budget, **kw)

    monkeypatch.setattr(stage4_eval, "choose_threshold", spy)
    monkeypatch.setattr(stage4_eval, "cosine", _fake_cos)
    stage4_eval.run_pairs(["cosine"], data_dir=data, out_dir=out)

    assert seen and set(seen) == {300}
    df = pd.read_csv(out / "stage4_pairs.csv")
    assert set(df["budget"]) == BUDGETS
    assert "oracle_reuse" in df.columns
    assert set(df["test_set"]) == {"test_qqp", "test_paws", "test_stage1"}
    assert list(df.columns) == ["system", "test_set", "budget", "threshold", "reuse", "reuse_lo",
                                "reuse_hi", "measured_wrong", "served", "flag_missed_budget",
                                "oracle_reuse", "may_have_seen_test"]
    assert not df["may_have_seen_test"].any()


def test_types_csv_and_seen_flags(tmp_path, monkeypatch):
    data, out = _fixture(tmp_path)
    monkeypatch.setattr(stage4_eval, "cosine", _fake_cos)
    stage4_eval.run_pairs(["cosine"], data_dir=data, out_dir=out)
    t = pd.read_csv(out / "stage4_types.csv")
    assert list(t.columns) == ["system", "type", "pass_rate", "seen_in_training"]
    assert set(t["type"]) == {"number", "ctrl_reword", "word_sense", "role_swap", "antonym"}
    assert not t["seen_in_training"].any()


def test_seen_in_training_rules():
    f = stage4_eval.seen_in_training
    assert f("verifier:main", "number") and not f("verifier:main", "word_sense")
    assert not f("verifier:heldout", "role_swap") and not f("verifier:heldout", "antonym")
    assert f("verifier:heldout", "number")
    assert not f("verifier:qqp", "number") and not f("verifier:qqp_paws", "number")
    assert not f("cosine", "number")


def test_unreachable_and_missing_model(tmp_path, monkeypatch, capsys):
    data, out = _fixture(tmp_path)
    monkeypatch.setattr(stage4_eval, "cosine", _fake_cos)
    monkeypatch.setattr(stage4_eval, "choose_threshold", lambda *a, **k: None)
    stage4_eval.run_pairs(["cosine", "verifier:nope"], data_dir=data, out_dir=out,
                          models_dir=tmp_path / "models")
    df = pd.read_csv(out / "stage4_pairs.csv")
    assert (df["threshold"] == "not reachable").all()
    assert df["reuse"].isna().all()
    assert set(df["system"]) == {"cosine"}
    assert "verifier:nope" in capsys.readouterr().out


def test_cos_cache_reused_and_invalidated(tmp_path, monkeypatch):
    data, out = _fixture(tmp_path)
    calls = []

    def counting(a, b):
        calls.append(len(a))
        return _fake_cos(a, b)

    monkeypatch.setattr(stage4_eval, "cosine", counting)
    stage4_eval.run_pairs(["cosine"], data_dir=data, out_dir=out)
    n1 = len(calls)
    assert (data / "cos_test_qqp.npy").exists()
    stage4_eval.run_pairs(["cosine"], data_dir=data, out_dir=out)
    assert len(calls) == n1
    np.save(data / "cos_test_qqp.npy", np.zeros(3))  # wrong length -> recompute
    stage4_eval.run_pairs(["cosine"], data_dir=data, out_dir=out)
    assert len(calls) == n1 + 1


def test_cos_cache_fingerprint_detects_reorder(tmp_path, monkeypatch):
    data, out = _fixture(tmp_path)
    calls = []

    def counting(a, b):
        calls.append(len(a))
        return _fake_cos(a, b)

    monkeypatch.setattr(stage4_eval, "cosine", counting)
    stage4_eval.run_pairs(["cosine"], data_dir=data, out_dir=out)
    n1 = len(calls)
    df = pd.read_parquet(data / "test_qqp.parquet")
    df.iloc[::-1].reset_index(drop=True).to_parquet(data / "test_qqp.parquet")  # same size, reordered
    stage4_eval.run_pairs(["cosine"], data_dir=data, out_dir=out)
    assert len(calls) == n1 + 1


def test_thresholds_independent_of_test_labels(tmp_path, monkeypatch):
    data, out = _fixture(tmp_path)
    monkeypatch.setattr(stage4_eval, "cosine", _fake_cos)
    stage4_eval.run_pairs(["cosine"], data_dir=data, out_dir=out)
    a = pd.read_csv(out / "stage4_pairs.csv")
    for n in ("test_qqp", "test_paws", "test_stage1"):
        d = pd.read_parquet(data / f"{n}.parquet")
        d["label"] = 1 - d["label"]
        d.to_parquet(data / f"{n}.parquet")
    stage4_eval.run_pairs(["cosine"], data_dir=data, out_dir=out)
    b = pd.read_csv(out / "stage4_pairs.csv")
    assert a["threshold"].tolist() == b["threshold"].tolist()
