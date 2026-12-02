import numpy as np
import pandas as pd

import stage4_eval
from stage4.cache_eval import duplicate_groups, judge, nearest


def test_transitive_duplicates_are_correct():
    p = pd.DataFrame({"a": ["A?", "B?"], "b": ["B?", "C?"], "label": [1, 1]})
    assert judge("a?", "c?", duplicate_groups(p), set()) == "correct"


def test_exact_match_is_correct_and_unknown_is_separate():
    g = duplicate_groups(pd.DataFrame({"a": ["X"], "b": ["Y"], "label": [0]}))
    assert judge("Same q", "same  Q", g, set()) == "correct"
    assert judge("X", "Y", g, {("x", "y")}) == "wrong_labelled"
    assert judge("X", "Z", g, {("x", "y")}) == "unknown"


def test_negatives_either_order_and_negatives_do_not_group():
    g = duplicate_groups(pd.DataFrame({"a": ["X"], "b": ["Y"], "label": [0]}))
    assert judge("Y", "X", g, {("x", "y")}) == "wrong_labelled"
    assert "x" not in g


def _fake_embed(texts):
    # text "k:<angle>" -> unit vector at that angle
    out = []
    for t in texts:
        ang = float(t.split(":")[1])
        out.append([np.cos(ang), np.sin(ang)])
    return np.array(out, dtype=np.float32)


def test_nearest_with_and_without_exact_match():
    cache = ["c:0.0", "c:1.0", "c:2.0"]
    queries = ["c:0.0", "q:1.1"]
    idx, cos = nearest(queries, cache, _fake_embed, exclude_exact=False, chunk=1)
    assert list(idx) == [0, 1]
    assert abs(cos[0] - 1.0) < 1e-5
    idx, cos = nearest(queries, cache, _fake_embed, exclude_exact=True, chunk=1)
    assert idx[0] == 1  # own text excluded -> next nearest (angle 1.0)
    assert idx[1] == 1  # different text, unaffected


def test_nearest_excluded_only_entry_gives_minus_one():
    idx, cos = nearest(["c:0.0"], ["c:0.0"], _fake_embed, exclude_exact=True)
    assert idx[0] == -1


def _cache_fixture(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    rng = np.random.default_rng(0)
    n = 400
    ang = rng.random(n) * 3.0
    a = [f"Q{i}:{ang[i]:.6f}" for i in range(n)]
    # b is a near-copy of a (duplicate) half of the time, a random question otherwise
    lab = rng.integers(0, 2, n)
    b = [f"R{i}:{ang[i] + 0.01 * rng.random():.6f}" if lab[i] else f"S{i}:{rng.random() * 3:.6f}"
         for i in range(n)]
    pd.DataFrame({"a": a, "b": b, "label": lab}).to_parquet(d / "test_qqp.parquet")
    dev = pd.DataFrame({"a": a, "b": b, "label": lab})
    dev["cos"] = np.clip(0.7 + 0.29 * lab * rng.random(n) + 0.01 * rng.random(n), 0, 0.999)
    dev.to_parquet(d / "threshold_dev.parquet")
    return d, tmp_path / "res"


def test_run_cache_schema_and_rates(tmp_path, monkeypatch):
    data, out = _cache_fixture(tmp_path)
    monkeypatch.setattr(stage4_eval, "embed", _fake_embed)
    monkeypatch.setattr(stage4_eval, "cosine",
                        lambda a, b: np.array([float(np.dot(_fake_embed([x])[0], _fake_embed([y])[0]))
                                               for x, y in zip(a, b)]))
    df = stage4_eval.run_cache(["cosine"], data_dir=data, out_dir=out)
    assert list(df.columns) == ["system", "budget", "served_rate", "wrong_served_rate",
                                "unknown_share_of_wrong", "exact_match_included", "may_have_seen_test"]
    assert len(df) == 6  # 3 budgets x 2 settings
    assert set(df["exact_match_included"]) == {True, False}
    ok = df.dropna(subset=["wrong_served_rate"])
    assert ((ok["served_rate"] >= 0) & (ok["served_rate"] <= 1)).all()
    assert ((ok["wrong_served_rate"] >= 0) & (ok["wrong_served_rate"] <= 1)).all()
    assert (out / "stage4_cache.csv").exists()


def _exact_fixture(tmp_path, dev_labels_pos):
    d = tmp_path / "data"
    d.mkdir()
    rows = [("A0:0.0", "B0:0.1", 1),    # nn A0, same group -> correct
            ("A1:1.5", "B1:1.55", 0),   # nn A1, labelled negative -> wrong_labelled
            ("A2:3.0", "B3:1.45", 1),   # nn A1, no relation -> unknown
            ("A0:0.0", "B4:2.0", 0),    # nn too far (cos < 0.95) -> not served
            ("A2:3.0", "a1:1.5", 0)]    # exact text of cache entry A1
    pd.DataFrame(rows, columns=["a", "b", "label"]).to_parquet(d / "test_qqp.parquet")
    n = 30
    dev = pd.DataFrame({"a": ["x"] * (2 * n), "b": ["y"] * (2 * n),
                        "label": [1 if dev_labels_pos else 0] * n + [0] * n,
                        "cos": [0.95] * n + [0.75] * n})
    dev.to_parquet(d / "threshold_dev.parquet")
    return d, tmp_path / "res"


def test_run_cache_exact_counts(tmp_path, monkeypatch):
    data, out = _exact_fixture(tmp_path, dev_labels_pos=True)
    monkeypatch.setattr(stage4_eval, "embed", _fake_embed)
    df = stage4_eval.run_cache(["cosine"], data_dir=data, out_dir=out)
    inc = df[df["exact_match_included"]]
    exc = df[~df["exact_match_included"]]
    assert len(inc) == len(exc) == 3
    for _, r in inc.iterrows():  # 4 of 5 served: 1 wrong_labelled + 1 unknown
        assert r["served_rate"] == 0.8
        assert r["wrong_served_rate"] == 0.5
        assert r["unknown_share_of_wrong"] == 0.5
    for _, r in exc.iterrows():  # exact row loses its self-match: 3 of 5 served
        assert r["served_rate"] == 0.6
        assert abs(r["wrong_served_rate"] - 2 / 3) < 1e-12
        assert r["unknown_share_of_wrong"] == 0.5
    assert (exc["served_rate"].to_numpy() <= inc["served_rate"].to_numpy()).all()
    assert not df["may_have_seen_test"].any()


def test_run_cache_unreachable_threshold(tmp_path, monkeypatch, capsys):
    data, out = _exact_fixture(tmp_path, dev_labels_pos=False)
    monkeypatch.setattr(stage4_eval, "embed", _fake_embed)
    df = stage4_eval.run_cache(["cosine"], data_dir=data, out_dir=out)
    assert (df["served_rate"] == 0).all()
    assert df["wrong_served_rate"].isna().all()
    assert df["unknown_share_of_wrong"].isna().all()
    assert capsys.readouterr().out.count("unreachable") == 3  # once per budget, not per setting
