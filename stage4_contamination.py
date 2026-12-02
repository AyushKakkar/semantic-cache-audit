"""Measure how much of our test data the off-the-shelf quora_ce model was trained on.

cross-encoder/quora-distilroberta-base was trained with the old sentence-transformers
example on quora-IR-dataset.zip (classification/train_pairs.tsv, with dev_pairs.tsv for
early stopping). This script compares those pairs with our QQP test set.

Needs data/external/quora_ir/x/classification/*.tsv (git-ignored; see README).
Writes results/stage4_contamination.json (counts only, no text).
"""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stage4.data import norm

ROOT = Path(__file__).parent
QIR = ROOT / "data/external/quora_ir/x/classification"


def pair_key(a, b):
    a, b = norm(a), norm(b)
    return (a, b) if a <= b else (b, a)


def load_tsv(path):
    df = pd.read_csv(path, sep="\t", quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False)
    return df


def main():
    train = load_tsv(QIR / "train_pairs.tsv")
    dev = load_tsv(QIR / "dev_pairs.tsv")
    seen = pd.concat([train, dev])
    seen_pairs = {pair_key(a, b) for a, b in zip(seen.question1, seen.question2)}
    train_pairs = {pair_key(a, b) for a, b in zip(train.question1, train.question2)}
    seen_qs = {norm(q) for q in pd.concat([seen.question1, seen.question2])}

    test = pd.read_parquet(ROOT / "data/stage4/test_qqp.parquet")
    cos = np.load(ROOT / "data/stage4/cos_test_qqp.npy")
    keys = [pair_key(a, b) for a, b in zip(test.a, test.b)]
    in_train = np.array([k in train_pairs for k in keys])
    in_seen = np.array([k in seen_pairs for k in keys])
    both_q = np.array([norm(a) in seen_qs and norm(b) in seen_qs for a, b in zip(test.a, test.b)])
    any_q = np.array([norm(a) in seen_qs or norm(b) in seen_qs for a, b in zip(test.a, test.b)])
    cand = cos >= 0.70
    dup = test.label.to_numpy() == 1

    def share(mask, sub):
        return round(float(mask[sub].mean()), 4) if sub.any() else None

    out = {
        "quora_ir_train_pairs": len(train),
        "quora_ir_dev_pairs": len(dev),
        "test_qqp_pairs": len(test),
        "candidates_cos_ge_0.70": int(cand.sum()),
        "pair_in_quora_ir_train": {"all": share(in_train, np.ones_like(cand)), "candidates": share(in_train, cand),
                                    "candidate_duplicates": share(in_train, cand & dup)},
        "pair_in_quora_ir_train_or_dev": {"all": share(in_seen, np.ones_like(cand)), "candidates": share(in_seen, cand),
                                           "candidate_duplicates": share(in_seen, cand & dup)},
        "both_questions_seen": {"all": share(both_q, np.ones_like(cand)), "candidates": share(both_q, cand)},
        "any_question_seen": {"all": share(any_q, np.ones_like(cand)), "candidates": share(any_q, cand)},
    }
    (ROOT / "results/stage4_contamination.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
