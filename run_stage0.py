"""Stage 0: how often does a plain similarity-threshold cache serve a wrong answer?

For every labelled pair (a, b) we pretend `a` is already in the cache and `b`
arrives. If cosine(a, b) >= threshold the cache "hits" and returns a's answer.
  - hit on a label-1 pair  -> correct reuse
  - hit on a label-0 pair  -> FALSE HIT (wrong answer served)

Outputs (results/):
  sweep.csv               metrics per dataset x model x threshold
  false_hits_examples.csv highest-scoring false hits at the 0.80 default
  stage0_chart.png        precision-of-hits and recall vs threshold
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).parent
DATA, OUT = ROOT / "data", ROOT / "results"
OUT.mkdir(exist_ok=True)

# name -> prefix the model expects on each input
MODELS = {
    "sentence-transformers/all-MiniLM-L6-v2": "",  # GPTCache / many tutorials
    "BAAI/bge-small-en-v1.5": "",
    "intfloat/e5-small-v2": "query: ",
}
DATASETS = {
    "QQP (Quora, real questions)": "qqp_validation.parquet",
    "PAWS (hard look-alikes)": "paws_test.parquet",
}
THRESHOLDS = np.round(np.arange(0.70, 0.991, 0.01), 2)
DEFAULT = 0.80
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def cosine_scores(model, prefix, a, b):
    texts = list(dict.fromkeys(list(a) + list(b)))  # dedupe, keep order
    emb = model.encode([prefix + t for t in texts], batch_size=256,
                       normalize_embeddings=True, show_progress_bar=False)
    idx = {t: i for i, t in enumerate(texts)}
    ea = emb[[idx[t] for t in a]]
    eb = emb[[idx[t] for t in b]]
    return (ea * eb).sum(axis=1)


def metrics(scores, labels, t):
    hit = scores >= t
    pos, neg = labels == 1, labels == 0
    hits = hit.sum()
    false_hits = (hit & neg).sum()
    # balanced = as if duplicates and non-duplicates arrived equally often
    tpr = (hit & pos).sum() / pos.sum()
    fpr = false_hits / neg.sum()
    return {
        "threshold": t,
        "hit_rate": hits / len(labels),
        "precision_of_hits": 1 - false_hits / hits if hits else np.nan,
        "wrong_share_of_hits": false_hits / hits if hits else np.nan,
        "recall_duplicates_caught": tpr,
        "false_hit_rate_on_nonduplicates": fpr,
        "balanced_precision": tpr / (tpr + fpr) if (tpr + fpr) else np.nan,
    }


def main():
    frames = {k: pd.read_parquet(DATA / v) for k, v in DATASETS.items()}
    rows, examples = [], []
    for mname, prefix in MODELS.items():
        model = SentenceTransformer(mname, device=DEVICE)
        for dname, df in frames.items():
            s = cosine_scores(model, prefix, df.a.tolist(), df.b.tolist())
            y = df.label.to_numpy()
            for t in THRESHOLDS:
                rows.append({"dataset": dname, "model": mname.split("/")[-1],
                             **metrics(s, y, t)})
            fh = df.assign(score=s)[(s >= DEFAULT) & (y == 0)]
            examples.append(fh.nlargest(15, "score").assign(
                dataset=dname, model=mname.split("/")[-1]))
            print(f"done {mname} on {dname}")

    sweep = pd.DataFrame(rows)
    sweep.to_csv(OUT / "sweep.csv", index=False)
    pd.concat(examples).to_csv(OUT / "false_hits_examples.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, dname in zip(axes, DATASETS):
        for m, g in sweep[sweep.dataset == dname].groupby("model"):
            line, = ax.plot(g.threshold, g.precision_of_hits, label=f"{m} precision")
            ax.plot(g.threshold, g.recall_duplicates_caught, ls="--",
                    color=line.get_color(), label=f"{m} recall")
        ax.axvline(DEFAULT, color="grey", lw=1, ls=":")
        ax.set_title(dname)
        ax.set_xlabel("cosine similarity threshold")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("share")
    axes[1].legend(fontsize=7, loc="lower left")
    fig.suptitle("Solid: share of cache hits that are correct.  Dashed: share of true duplicates caught.")
    fig.tight_layout()
    fig.savefig(OUT / "stage0_chart.png", dpi=150)

    view = sweep[sweep.threshold.isin([0.70, 0.80, 0.90, 0.95, 0.99])]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(view.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
