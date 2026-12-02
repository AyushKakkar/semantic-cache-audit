"""Stage 4: train a cross-encoder verifier (does a cached answer fit a new question?).

Resumable: re-running the same command continues from the latest checkpoint-*.
STAGE4_TINY=<n> subsamples each source to n rows for a fast smoke run.
"""
import argparse
import os
import re
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from sentence_transformers import CrossEncoder
from sentence_transformers.cross_encoder import CrossEncoderTrainer, CrossEncoderTrainingArguments
from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

from stage4.data import split_by_component

BASE = "cross-encoder/ms-marco-MiniLM-L6-v2"
DATA = Path(__file__).resolve().parent / "data" / "stage4"
VARIANTS = {
    "qqp": ["qqp_train"],
    "qqp_paws": ["qqp_train", "paws_train"],
    "main": ["qqp_train", "paws_train", "edits_all"],
    "heldout": ["qqp_train", "paws_train", "edits_heldout"],
}
SEED = 42
BATCH, LR, WARMUP = 32, 2e-5, 0.05
SAVE_STEPS = 500          # ~ <=10 min of work between checkpoints (see report for throughput)
DEV_FRAC, DEV_MAX = 0.05, 4000


def load_variant(variant: str, tiny: int | None) -> pd.DataFrame:
    parts = []
    for name in VARIANTS[variant]:
        df = pd.read_parquet(DATA / f"{name}.parquet")[["a", "b", "label"]]
        if tiny:
            df = df.sample(n=min(tiny, len(df)), random_state=SEED)
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def latest_checkpoint(d: Path):
    cks = [p for p in d.glob("checkpoint-*") if re.fullmatch(r"checkpoint-\d+", p.name)]
    return max(cks, key=lambda p: int(p.name.split("-")[1])) if cks else None


def to_ds(df: pd.DataFrame) -> Dataset:
    return Dataset.from_dict({"sentence1": df["a"].astype(str).tolist(),
                              "sentence2": df["b"].astype(str).tolist(),
                              "label": df["label"].astype(float).tolist()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(VARIANTS))
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--out", default="models")
    ap.add_argument("--base", default=BASE, help="starting model (default: %(default)s)")
    ap.add_argument("--name", default=None, help="output folder name (default: the variant)")
    ap.add_argument("--lr", type=float, default=LR)
    args = ap.parse_args()

    tiny = int(os.environ["STAGE4_TINY"]) if os.environ.get("STAGE4_TINY") else None
    out = Path(args.out) / (args.name or args.variant)
    out.mkdir(parents=True, exist_ok=True)

    df = load_variant(args.variant, tiny)
    train_df, dev_df = split_by_component(df, DEV_FRAC, seed=0)
    if len(dev_df) > DEV_MAX:
        dev_df = dev_df.sample(n=DEV_MAX, random_state=SEED)
    print(f"variant={args.variant} base={args.base} lr={args.lr} train={len(train_df)} dev={len(dev_df)}", flush=True)

    ckpt = latest_checkpoint(out)
    # resuming: the checkpoint's own weights are loaded by the trainer; base model is a shell
    model = CrossEncoder(args.base, num_labels=1, max_length=128)

    save_steps = 2 if tiny else SAVE_STEPS
    batch = 8 if tiny else BATCH
    targs = CrossEncoderTrainingArguments(
        output_dir=str(out),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=batch,
        per_device_eval_batch_size=64,
        learning_rate=args.lr,
        warmup_ratio=WARMUP,
        seed=SEED,
        data_seed=SEED,
        eval_strategy="steps",
        eval_steps=save_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=3,
        logging_steps=1 if tiny else 50,
        report_to="none",
    )
    trainer = CrossEncoderTrainer(
        model=model, args=targs, train_dataset=to_ds(train_df), eval_dataset=to_ds(dev_df),
        loss=BinaryCrossEntropyLoss(model),
    )
    if ckpt:
        print(f"Resuming from {ckpt}", flush=True)
        trainer.train(resume_from_checkpoint=str(ckpt))
    else:
        trainer.train()
    final = out / "final"
    model.save_pretrained(str(final))
    print(f"Saved {final}", flush=True)


if __name__ == "__main__":
    main()
