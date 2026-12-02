"""Stage 4 evaluation. Subcommand `pairs`: for each system, how many true
duplicates are served while at most 1%/5%/10% of served hits are wrong.

Thresholds are chosen ONLY on the shared threshold-dev set, then applied
unchanged to each test set. `oracle_reuse` (threshold chosen on the test set
itself) is an upper bound reported for reference, never used for selection.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from stage4 import metrics
from stage4.metrics import bootstrap_ci, choose_threshold, served_stats
from stage4.cache_eval import duplicate_groups, judge, nearest
from stage4.data import norm
from stage4.systems import CONTAMINATED, FLOOR, WordFilter, cosine, embed, score_pairs

ROOT = Path(__file__).resolve().parent
BUDGETS = (0.01, 0.05, 0.10)
TEST_SETS = ("test_qqp", "test_paws", "test_stage1")
WF_SAMPLE = 30_000
PAIR_COLS = ["system", "test_set", "budget", "threshold", "reuse", "reuse_lo", "reuse_hi",
             "measured_wrong", "served", "flag_missed_budget", "oracle_reuse", "may_have_seen_test"]
UNREACHABLE = "not reachable"
CACHE_COLS = ["system", "budget", "served_rate", "wrong_served_rate", "unknown_share_of_wrong",
              "exact_match_included", "may_have_seen_test"]


def seen_in_training(system: str, typ: str) -> bool:
    """Did this system's training data include edits of this Stage 1 type?"""
    if not system.startswith("verifier:"):
        return False
    variant = system.split(":", 1)[1]
    if variant in ("qqp", "qqp_paws"):
        return False
    if typ == "word_sense":
        return False
    if variant == "heldout" and typ in ("role_swap", "antonym"):
        return False
    return True


def _fingerprint(df: pd.DataFrame) -> str:
    return hashlib.sha1("\n".join(df["a"].astype(str) + "\t" + df["b"].astype(str)).encode()).hexdigest()


def _test_cos(name: str, df: pd.DataFrame, data_dir: Path) -> np.ndarray:
    """MiniLM cos for a test set, cached by row order with a content fingerprint;
    recomputed on length or fingerprint mismatch (or missing fingerprint)."""
    path = data_dir / f"cos_{name}.npy"
    fp_path = data_dir / f"cos_{name}.sha1"
    fp = _fingerprint(df)
    if path.exists() and fp_path.exists() and fp_path.read_text().strip() == fp:
        c = np.load(path)
        if len(c) == len(df):
            return c
    c = np.asarray(cosine(list(df["a"]), list(df["b"])), dtype=float)
    np.save(path, c)
    fp_path.write_text(fp)
    return c


def _fit_wordfilter(data_dir: Path) -> WordFilter:
    """Ruling R5: seeded 30k sample of training pairs only, restricted to cos >= FLOOR."""
    parts = [pd.read_parquet(data_dir / f"{n}.parquet")[["a", "b", "label"]]
             for n in ("qqp_train", "paws_train", "edits_all")]
    df = pd.concat(parts, ignore_index=True)
    df = df.sample(n=min(WF_SAMPLE, len(df)), random_state=0).reset_index(drop=True)
    df["cos"] = cosine(list(df["a"]), list(df["b"]))
    return WordFilter().fit(df[df["cos"] >= FLOOR].reset_index(drop=True))


def _model_path(system: str, models_dir: Path):
    if not system.startswith("verifier:"):
        return None
    return models_dir / system.split(":", 1)[1] / "final"


def run_pairs(systems, data_dir=None, out_dir=None, models_dir=None, n_boot=1000):
    data_dir = Path(data_dir or ROOT / "data" / "stage4")
    out_dir = Path(out_dir or ROOT / "results")
    models_dir = Path(models_dir or ROOT / "models")
    out_dir.mkdir(parents=True, exist_ok=True)

    active = []
    for s in systems:
        mp = _model_path(s, models_dir)
        if mp is not None and not mp.exists():
            print(f"WARNING: skipping {s}: {mp} not found")
            continue
        active.append(s)

    dev = pd.read_parquet(data_dir / "threshold_dev.parquet")
    tests = {}
    for name in TEST_SETS:
        df = pd.read_parquet(data_dir / f"{name}.parquet")
        tests[name] = (df, _test_cos(name, df, data_dir))
    wf = _fit_wordfilter(data_dir) if "wordfilter" in active else None

    def score(s, df, cos):
        mp = _model_path(s, models_dir)
        base = "verifier" if mp is not None else s
        return score_pairs(base, list(df["a"]), list(df["b"]), cos,
                           model_path=str(mp) if mp else None, wordfilter=wf)

    rows, type_rows = [], []
    for s in active:
        dev_scores = score(s, dev, dev["cos"].to_numpy())
        dev_y = dev["label"].to_numpy()
        thr = {b: choose_threshold(dev_scores, dev_y, b) for b in BUDGETS}  # dev only
        for name, (df, cos) in tests.items():
            sc, y = score(s, df, cos), df["label"].to_numpy()
            for b in BUDGETS:
                t = thr[b]
                st = served_stats(sc, y, t)
                lo, hi = bootstrap_ci(sc, y, t, n=n_boot)
                # Oracle: labelled upper bound only; deliberately via the module, not the
                # dev-selection entry point above.
                orc = served_stats(sc, y, metrics.choose_threshold(sc, y, b))["reuse"]
                reachable = t is not None
                wrong = st["wrong_share"] if reachable and st["served"] else float("nan")
                rows.append({
                    "system": s, "test_set": name, "budget": b,
                    "threshold": t if reachable else UNREACHABLE,
                    "reuse": st["reuse"] if reachable else float("nan"),
                    "reuse_lo": lo, "reuse_hi": hi, "measured_wrong": wrong,
                    "served": st["served"],
                    "flag_missed_budget": bool(reachable and wrong > b + 0.01),
                    "oracle_reuse": orc if orc is not None else float("nan"),
                    "may_have_seen_test": s in CONTAMINATED,
                })
            if name == "test_stage1":
                t = thr[0.05]
                types_arr = df["type"].to_numpy()
                for typ in pd.unique(types_arr):
                    idx = np.flatnonzero(types_arr == typ)
                    rate = float(np.mean(np.isfinite(sc[idx]) & (sc[idx] >= t))) if t is not None else float("nan")
                    type_rows.append({"system": s, "type": typ, "pass_rate": rate,
                                      "seen_in_training": seen_in_training(s, typ)})
    pairs = pd.DataFrame(rows, columns=PAIR_COLS)
    types = pd.DataFrame(type_rows, columns=["system", "type", "pass_rate", "seen_in_training"])
    pairs.to_csv(out_dir / "stage4_pairs.csv", index=False)
    types.to_csv(out_dir / "stage4_types.csv", index=False)
    return pairs, types


def run_cache(systems, data_dir=None, out_dir=None, models_dir=None):
    """Live-cache simulation: cache = distinct test_qqp `a` questions, queries = every `b`."""
    data_dir = Path(data_dir or ROOT / "data" / "stage4")
    out_dir = Path(out_dir or ROOT / "results")
    models_dir = Path(models_dir or ROOT / "models")
    out_dir.mkdir(parents=True, exist_ok=True)

    active = []
    for s in systems:
        mp = _model_path(s, models_dir)
        if mp is not None and not mp.exists():
            print(f"WARNING: skipping {s}: {mp} not found")
            continue
        active.append(s)

    dev = pd.read_parquet(data_dir / "threshold_dev.parquet")
    test = pd.read_parquet(data_dir / "test_qqp.parquet")
    wf = _fit_wordfilter(data_dir) if "wordfilter" in active else None

    first = {}
    for t in test["a"]:
        first.setdefault(norm(t), t)
    cache = list(first.values())
    queries = list(test["b"])
    groups = duplicate_groups(test)
    neg = test[test["label"].astype(int) == 0]
    negatives = {(norm(a), norm(b)) for a, b in zip(neg["a"], neg["b"])}

    nn = {inc: nearest(queries, cache, embed, exclude_exact=not inc) for inc in (True, False)}

    def score(s, a, b, cos):
        mp = _model_path(s, models_dir)
        base = "verifier" if mp is not None else s
        return score_pairs(base, a, b, cos, model_path=str(mp) if mp else None, wordfilter=wf)

    rows = []
    for s in active:
        dev_scores = score(s, list(dev["a"]), list(dev["b"]), dev["cos"].to_numpy())
        dev_y = dev["label"].to_numpy()
        thr = {b: choose_threshold(dev_scores, dev_y, b) for b in BUDGETS}  # dev only
        for b in BUDGETS:
            if thr[b] is None:
                print(f"NOTE: {s} budget {b}: threshold unreachable on dev; serves nothing")
        for inc in (True, False):
            idx, cos = nn[inc]
            have = idx >= 0
            retrieved = [cache[i] if i >= 0 else "" for i in idx]
            sc = np.full(len(queries), -np.inf)
            h = np.flatnonzero(have)
            if len(h):
                sc[h] = score(s, [retrieved[i] for i in h], [queries[i] for i in h], cos[h])
            for b in BUDGETS:
                t = thr[b]
                if t is None:
                    served = np.zeros(len(queries), dtype=bool)
                else:
                    served = np.isfinite(sc) & (sc >= t)
                n_srv = int(served.sum())
                verdicts = [judge(queries[i], retrieved[i], groups, negatives) for i in np.flatnonzero(served)]
                n_wrong = sum(v == "wrong_labelled" for v in verdicts)
                n_unk = sum(v == "unknown" for v in verdicts)
                nan = float("nan")
                rows.append({
                    "system": s, "budget": b,
                    "served_rate": n_srv / len(queries) if queries else 0.0,
                    "wrong_served_rate": (n_wrong + n_unk) / n_srv if t is not None and n_srv else nan,
                    "unknown_share_of_wrong": n_unk / (n_wrong + n_unk) if n_wrong + n_unk else nan,
                    "exact_match_included": inc,
                    "may_have_seen_test": s in CONTAMINATED,
                })
    df = pd.DataFrame(rows, columns=CACHE_COLS)
    df.to_csv(out_dir / "stage4_cache.csv", index=False)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pairs", help="pair-setting evaluation")
    p.add_argument("--systems", default="cosine,guard,wordfilter,bge_reranker,quora_ce,verifier:main")
    c = sub.add_parser("cache", help="live-cache simulation")
    c.add_argument("--systems", default="cosine,guard,wordfilter,bge_reranker,quora_ce,verifier:main")
    args = ap.parse_args(argv)
    if args.cmd == "cache":
        print(run_cache([s.strip() for s in args.systems.split(",") if s.strip()]).to_string(index=False))
        return
    if args.cmd == "pairs":
        pairs, _ = run_pairs([s.strip() for s in args.systems.split(",") if s.strip()])
        show = pairs[pairs["budget"] == 0.05][["system", "test_set", "threshold", "reuse", "reuse_lo",
                                               "reuse_hi", "measured_wrong", "served", "oracle_reuse"]]
        print(show.to_string(index=False))


if __name__ == "__main__":
    main()
