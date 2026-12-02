"""Reuse at an error budget: how many true duplicates a cache serves while
at most `budget` of the served hits are wrong. Scores of -inf mean "rejected,
never served"."""
import numpy as np


def _served_mask(scores, t):
    return np.isfinite(scores) & (scores >= t)


def choose_threshold(scores, labels, budget, min_hits=20):
    """Return the finite score value t (serve when score >= t) that serves the
    most true duplicates with wrong share <= budget and >= min_hits served.
    Ties on true duplicates go to the higher threshold. None if unreachable."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(int)
    keep = np.isfinite(scores)
    s, y = scores[keep], labels[keep]
    if s.size == 0:
        return None
    vals, inv = np.unique(s, return_inverse=True)  # ascending unique scores
    pos = np.bincount(inv, weights=y, minlength=len(vals))
    cnt = np.bincount(inv, minlength=len(vals)).astype(float)
    # served at threshold vals[i] = everything with score >= vals[i]
    tp = np.cumsum(pos[::-1])[::-1]
    served = np.cumsum(cnt[::-1])[::-1]
    wrong = (served - tp) / served
    ok = (served >= min_hits) & (wrong <= budget)
    if not ok.any():
        return None
    best_tp = tp[ok].max()
    return float(vals[ok & (tp == best_tp)].max())


def served_stats(scores, labels, t):
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(int)
    if t is None:
        return {"served": 0, "wrong_share": 0.0, "reuse": None}
    m = _served_mask(scores, t)
    served = int(m.sum())
    tp = int(labels[m].sum())
    n_pos = int(labels.sum())
    return {
        "served": served,
        "wrong_share": (served - tp) / served if served else 0.0,
        "reuse": tp / n_pos if n_pos else 0.0,
    }


def bootstrap_ci(scores, labels, t, n=1000, seed=0):
    """95% percentile interval of `reuse`, resampling (score, label) pairs."""
    if t is None:
        return (float("nan"), float("nan"))
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(int)
    rng = np.random.default_rng(seed)
    size = len(scores)
    reuse = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, size, size)
        reuse[i] = served_stats(scores[idx], labels[idx], t)["reuse"]
    lo, hi = np.percentile(reuse, [2.5, 97.5])
    return (float(lo), float(hi))
