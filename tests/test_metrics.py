import numpy as np
import pytest

from stage4.metrics import bootstrap_ci, choose_threshold, served_stats


def test_choose_threshold_meets_budget():
    s = np.array([.99,.98,.97,.96,.95,.90,.80,.70]*5); y = np.array([1,1,1,1,0,1,0,0]*5)
    t = choose_threshold(s, y, 0.05, min_hits=1)
    assert t == pytest.approx(.96) and served_stats(s, y, t)["wrong_share"] == 0


def test_unreachable_budget_returns_none():
    s = np.linspace(.7, 1, 100); y = np.zeros(100, int)
    assert choose_threshold(s, y, 0.05) is None
    assert served_stats(s, y, None)["reuse"] is None


def test_neg_inf_never_served():
    s = np.array([-np.inf]*10 + [.9]*30); y = np.array([1]*10 + [1]*30)
    st = served_stats(s, y, choose_threshold(s, y, 0.05))
    assert st["served"] == 30 and st["reuse"] == pytest.approx(30/40)


def test_ties_are_deterministic():
    s = np.ones(50); y = np.array([1]*48 + [0]*2)
    assert choose_threshold(s, y, 0.05) == choose_threshold(s[::-1], y[::-1], 0.05) == 1.0


def test_bootstrap_ci_brackets_point():
    rng = np.random.default_rng(0); s = rng.random(2000); y = (s + rng.normal(0,.2,2000) > .5).astype(int)
    t = choose_threshold(s, y, .10); lo, hi = bootstrap_ci(s, y, t, n=200)
    assert lo <= served_stats(s, y, t)["reuse"] <= hi
