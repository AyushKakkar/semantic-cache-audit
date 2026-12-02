"""Stage 4 data prep: leakage-controlled train / threshold-dev / test files.

Writes data/stage4/*.parquet and leakage_report.json. Test questions are never
allowed into any training file (checked again at the end from the written files).
"""
import json
import sys
from pathlib import Path

import pandas as pd

from stage4.data import clean, drop_leaked, make_edits, norm, split_by_component

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "stage4"
FLOOR = 150_000
DEV_FRAC = 0.05
DEV_COS = 0.70
N_EDITS = 50_000
HELDOUT_EXCLUDE = frozenset({"role_swap", "antonym"})
SEED = 0


def qs(df):
    return set(df["a"].map(norm)) | set(df["b"].map(norm))


def embed_cos(df):
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=dev)
    texts = pd.unique(pd.concat([df["a"], df["b"]]))
    emb = model.encode(list(texts), batch_size=256, normalize_embeddings=True, show_progress_bar=False)
    idx = {t: i for i, t in enumerate(texts)}
    ea = emb[[idx[t] for t in df["a"]]]
    eb = emb[[idx[t] for t in df["b"]]]
    return (ea * eb).sum(1).astype(np.float32)


def main():
    from datasets import load_dataset

    OUT.mkdir(parents=True, exist_ok=True)
    report = {"rows": {}}

    # ---- test sets (unified schema) ----
    t_qqp = clean(pd.read_parquet(ROOT / "data" / "qqp_validation.parquet")[["a", "b", "label"]])
    t_qqp["source"] = "qqp_validation"
    t_paws = clean(pd.read_parquet(ROOT / "data" / "paws_test.parquet")[["a", "b", "label"]])
    t_paws["source"] = "paws_test"
    s1 = clean(pd.read_csv(ROOT / "data" / "stage1_pairs.csv"))
    t_s1 = pd.DataFrame({"a": s1.a, "b": s1.b, "label": (s1.expect == "hit").astype(int),
                         "type": s1.type, "source": "stage1"})
    forbidden = qs(t_qqp) | qs(t_paws) | qs(t_s1)
    print(f"forbidden normalised test questions: {len(forbidden)}")

    # ---- QQP train ----
    raw = load_dataset("nyu-mll/glue", "qqp", split="train").to_pandas()
    qqp = clean(raw.rename(columns={"question1": "a", "question2": "b"})[["a", "b", "label"]])
    qqp["source"] = "qqp_train"
    qqp_before = len(qqp)
    qqp = drop_leaked(qqp, forbidden)
    report["rows"]["qqp_train_raw_clean"] = qqp_before
    report["rows"]["qqp_train_after_leakage_filter"] = len(qqp)
    print(f"QQP train: {qqp_before} -> {len(qqp)} after leakage filter")

    # ---- threshold-dev split by connected component (never trained on) ----
    rest, dev = split_by_component(qqp, DEV_FRAC, seed=SEED)
    dev_questions = qs(dev)  # all held-out components, before the cos filter
    report["rows"]["qqp_train_final"] = len(rest)
    report["rows"]["threshold_dev_before_cos"] = len(dev)
    if len(rest) < FLOOR:
        msg = f"BLOCKED: QQP train has {len(rest)} rows after leakage filtering + dev split (< {FLOOR})"
        print(msg)
        report["blocked"] = msg
        (OUT / "leakage_report.json").write_text(json.dumps(report, indent=2))
        sys.exit(1)
    dev["cos"] = embed_cos(dev)
    dev = dev[dev.cos >= DEV_COS].reset_index(drop=True)
    report["rows"]["threshold_dev_final"] = len(dev)
    print(f"QQP train final: {len(rest)}; threshold-dev: {report['rows']['threshold_dev_before_cos']} -> {len(dev)} (cos>={DEV_COS})")

    # ---- PAWS train ----
    praw = load_dataset("google-research-datasets/paws", "labeled_final", split="train").to_pandas()
    paws = clean(praw.rename(columns={"sentence1": "a", "sentence2": "b"})[["a", "b", "label"]])
    paws["source"] = "paws_train"
    paws_before = len(paws)
    paws = drop_leaked(paws, forbidden)
    report["rows"]["paws_train_before"], report["rows"]["paws_train_after"] = paws_before, len(paws)
    print(f"PAWS train: {paws_before} -> {len(paws)}")

    # ---- edits: from remaining QQP-train questions only ----
    questions = [q.strip() for q in pd.concat([rest.a, rest.b]).unique() if 15 <= len(q.strip()) <= 160]
    edits_all = make_edits(questions, N_EDITS, seed=SEED)
    edits_held = make_edits(questions, N_EDITS, exclude=HELDOUT_EXCLUDE, seed=SEED)
    for name, e in (("edits_all", edits_all), ("edits_heldout", edits_held)):
        before = len(e)
        e = drop_leaked(e, forbidden | dev_questions)  # an edit text must not equal a dev question either
        report["rows"][f"{name}_before"], report["rows"][f"{name}_after"] = before, len(e)
        print(f"{name}: {before} -> {len(e)}")
        if name == "edits_all":
            edits_all = e
        else:
            edits_held = e

    # ---- write ----
    rest.to_parquet(OUT / "qqp_train.parquet", index=False)
    paws.to_parquet(OUT / "paws_train.parquet", index=False)
    edits_all.to_parquet(OUT / "edits_all.parquet", index=False)
    edits_held.to_parquet(OUT / "edits_heldout.parquet", index=False)
    dev.to_parquet(OUT / "threshold_dev.parquet", index=False)
    t_qqp.to_parquet(OUT / "test_qqp.parquet", index=False)
    t_paws.to_parquet(OUT / "test_paws.parquet", index=False)
    t_s1.to_parquet(OUT / "test_stage1.parquet", index=False)

    # ---- independent recount: re-read written files ----
    forb2 = set()
    for f in ("test_qqp", "test_paws", "test_stage1"):
        forb2 |= qs(pd.read_parquet(OUT / f"{f}.parquet"))
    overlap = {}
    for f in ("qqp_train", "paws_train", "edits_all", "edits_heldout", "threshold_dev"):
        overlap[f] = len(qs(pd.read_parquet(OUT / f"{f}.parquet")) & forb2)
    dev_train = len(qs(pd.read_parquet(OUT / "threshold_dev.parquet")) & qs(pd.read_parquet(OUT / "qqp_train.parquet")))
    edit_dev = len(qs(pd.read_parquet(OUT / "edits_all.parquet")) & dev_questions)
    report["overlap_with_test_after_filter"] = overlap
    report["overlap_total"] = sum(overlap.values())
    report["threshold_dev_vs_qqp_train_overlap"] = dev_train
    report["edits_questions_overlapping_threshold_dev_source"] = edit_dev
    (OUT / "leakage_report.json").write_text(json.dumps(report, indent=2))
    print(f"overlap after filter: {report['overlap_total']}  (per file: {overlap})")
    print(f"threshold-dev vs qqp_train shared questions: {dev_train}")
    if report["overlap_total"] != 0 or dev_train != 0 or edit_dev != 0:
        print("LEAKAGE DETECTED")
        sys.exit(2)


if __name__ == "__main__":
    main()
