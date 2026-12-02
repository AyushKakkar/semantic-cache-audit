"""Live-cache simulation helpers: judging a served answer and nearest-neighbour retrieval."""
import numpy as np
import pandas as pd

from stage4.data import norm


def duplicate_groups(pairs: pd.DataFrame) -> dict:
    """Normalised text -> group id, from connected components of label==1 pairs only."""
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pos = pairs[pairs["label"].astype(int) == 1]
    for a, b in zip(pos["a"], pos["b"]):
        ra, rb = find(norm(a)), find(norm(b))
        if ra != rb:
            parent[ra] = rb
    ids: dict[str, int] = {}
    return {t: ids.setdefault(find(t), len(ids)) for t in list(parent)}


def judge(query: str, retrieved: str, groups: dict, negatives: set) -> str:
    q, r = norm(query), norm(retrieved)
    if q == r:
        return "correct"
    if q in groups and r in groups and groups[q] == groups[r]:
        return "correct"
    if (q, r) in negatives or (r, q) in negatives:
        return "wrong_labelled"
    return "unknown"


def nearest(queries, cache, embed, exclude_exact: bool, chunk: int = 1024):
    """For each query, index into `cache` of the most cosine-similar entry (and that cosine).
    With exclude_exact, cache entries whose normalised text equals the query's are masked
    (index -1, cosine -inf if nothing is left)."""
    queries, cache = list(queries), list(cache)
    cm = np.asarray(embed(cache), dtype=np.float32)
    key_to_idx = {}
    for i, t in enumerate(cache):
        key_to_idx.setdefault(norm(t), []).append(i)
    idx = np.full(len(queries), -1, dtype=np.int64)
    cos = np.full(len(queries), -np.inf)
    for s in range(0, len(queries), chunk):
        qs = queries[s:s + chunk]
        sims = np.asarray(embed(qs), dtype=np.float32) @ cm.T
        if exclude_exact:
            for r, q in enumerate(qs):
                for j in key_to_idx.get(norm(q), ()):
                    sims[r, j] = -np.inf
        best = sims.argmax(axis=1)
        val = sims[np.arange(len(qs)), best]
        found = np.isfinite(val)
        idx[s:s + len(qs)] = np.where(found, best, -1)
        cos[s:s + len(qs)] = np.where(found, val, -np.inf)
    return idx, cos
