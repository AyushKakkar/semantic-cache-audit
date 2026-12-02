"""Fair re-score: QQP test pairs that quora_ce never saw in training.

Keeps only test_qqp pairs that are NOT in quora-IR classification train/dev pairs
(the data cross-encoder/quora-distilroberta-base was trained on), then reports every
system at the same dev-chosen thresholds as stage4_eval.py.

Writes results/stage4_unseen.csv.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from stage4.data import norm
from stage4.metrics import bootstrap_ci, choose_threshold, served_stats
from stage4_eval import BUDGETS, ROOT, _fit_wordfilter, _model_path, _test_cos
from stage4.systems import CONTAMINATED, score_pairs

QIR = ROOT / "data/external/quora_ir/x/classification"


def _key(a, b):
    a, b = norm(a), norm(b)
    return (a, b) if a <= b else (b, a)


def unseen_mask(test: pd.DataFrame) -> np.ndarray:
    seen = set()
    for f in ("train_pairs.tsv", "dev_pairs.tsv"):
        d = pd.read_csv(QIR / f, sep="\t", quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False)
        seen.update(_key(a, b) for a, b in zip(d.question1, d.question2))
    return np.array([_key(a, b) not in seen for a, b in zip(test.a, test.b)])


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--systems", nargs="+",
                   default=["guard", "wordfilter", "quora_ce", "verifier:qqp", "verifier:main"])
    p.add_argument("--out", default=str(ROOT / "results/stage4_unseen.csv"))
    args = p.parse_args(argv)

    data_dir, models_dir = ROOT / "data/stage4", ROOT / "models"
    dev = pd.read_parquet(data_dir / "threshold_dev.parquet")
    test = pd.read_parquet(data_dir / "test_qqp.parquet")
    cos = _test_cos("test_qqp", test, data_dir)
    keep = unseen_mask(test)
    sub, sub_cos = test[keep].reset_index(drop=True), cos[keep]
    print(f"unseen test_qqp pairs: {keep.sum()} of {len(test)} "
          f"({int((sub_cos >= 0.70).sum())} candidates, {int(sub.label.sum())} duplicates)")
    wf = _fit_wordfilter(data_dir) if "wordfilter" in args.systems else None

    rows = []
    for s in args.systems:
        mp = _model_path(s, models_dir)
        base = "verifier" if mp is not None else s
        sc_fn = lambda df, c: score_pairs(base, list(df.a), list(df.b), c,
                                          model_path=str(mp) if mp else None, wordfilter=wf)
        dev_sc = sc_fn(dev, dev["cos"].to_numpy())
        sc, y = sc_fn(sub, sub_cos), sub.label.to_numpy()
        for b in BUDGETS:
            t = choose_threshold(dev_sc, dev["label"].to_numpy(), b)
            st = served_stats(sc, y, t)
            lo, hi = bootstrap_ci(sc, y, t)
            rows.append({"system": s, "budget": b, "reuse": st["reuse"] if t is not None else float("nan"),
                         "reuse_lo": lo, "reuse_hi": hi,
                         "measured_wrong": st["wrong_share"] if t is not None and st["served"] else float("nan"),
                         "served": st["served"], "may_have_seen_test": s in CONTAMINATED})
        print(pd.DataFrame(rows[-len(BUDGETS):]).round(3).to_string(index=False))
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
