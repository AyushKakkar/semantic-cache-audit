"""Data helpers for the Stage 4 verifier: text normalisation, cleaning,
component-aware splitting, leakage filtering, and rule-based edit generation."""
import random

import numpy as np
import pandas as pd

import build_stage1


def norm(text) -> str:
    """Lowercase and collapse whitespace; used for every leakage comparison."""
    return " ".join(str(text).lower().split())


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows where a or b is missing or empty after strip."""
    ok = pd.Series(True, index=df.index)
    for c in ("a", "b"):
        ok &= df[c].notna() & (df[c].astype(str).str.strip() != "")
    return df[ok].reset_index(drop=True)


def components(df: pd.DataFrame) -> np.ndarray:
    """Component id per row: pairs sharing a (normalised) question are linked."""
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    na = [norm(t) for t in df["a"]]
    nb = [norm(t) for t in df["b"]]
    for x, y in zip(na, nb):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry
    ids: dict[str, int] = {}
    return np.array([ids.setdefault(find(x), len(ids)) for x in na])


def split_by_component(df: pd.DataFrame, frac: float, seed: int = 0):
    """Hold out ~frac of components (whole components, so no question is shared).
    Returns (rest, held_out)."""
    df = df.reset_index(drop=True)
    comp = components(df)
    uniq = np.unique(comp)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    k = max(1, int(round(len(uniq) * frac)))
    held_mask = np.isin(comp, uniq[:k])
    return df[~held_mask].reset_index(drop=True), df[held_mask].reset_index(drop=True)


def drop_leaked(df: pd.DataFrame, forbidden: set) -> pd.DataFrame:
    """Drop rows where either side's normalised text is in `forbidden` (normalised texts)."""
    bad = df["a"].map(norm).isin(forbidden) | df["b"].map(norm).isin(forbidden)
    return df[~bad].reset_index(drop=True)


def make_edits(questions, n: int, exclude: frozenset = frozenset(), seed: int = 0) -> pd.DataFrame:
    """Rule-edit pairs from build_stage1.RULES, round-robin over allowed types.
    label=1 for "hit" rules, 0 for "miss" rules. Deterministic given seed."""
    build_stage1.rng.seed(seed)
    qs = sorted({q.strip() for q in questions if q and q.strip()})
    types = [t for t in build_stage1.RULES if t not in exclude]
    gens = {}
    for i, t in enumerate(types):
        order = qs[:]
        random.Random(f"{seed}-{t}").shuffle(order)
        gens[t] = iter(order)
    rows, seen, live = [], set(), list(types)
    while len(rows) < n and live:
        for t in list(live):
            fn, expect = build_stage1.RULES[t]
            made = False
            for q in gens[t]:
                b = fn(q)
                if b and norm(b) != norm(q) and (q, b) not in seen:
                    seen.add((q, b))
                    rows.append({"a": q, "b": b, "label": int(expect == "hit"),
                                 "type": t, "source": "edit"})
                    made = True
                    break
            if not made:
                live.remove(t)
            if len(rows) >= n:
                break
    return pd.DataFrame(rows, columns=["a", "b", "label", "type", "source"])
