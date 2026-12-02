"""Stage 1: score the hard-case set with each embedding model.

For "miss" types (different answer) any score >= threshold is a FALSE HIT.
For "hit" controls (same answer) a score >= threshold is a correct catch.

Outputs (results/):
  stage1_scores.csv     every pair with its score per model
  stage1_table.csv      false-hit / catch rate per type, model, threshold
  stage1_safe_threshold.csv  threshold needed for <=5% false hits per type,
                             and how many real rewordings survive it
  stage1_chart.png      score distribution per type and model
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
OUT = ROOT / "results"
MODELS = {"all-MiniLM-L6-v2": ("sentence-transformers/all-MiniLM-L6-v2", ""),
          "bge-small-en-v1.5": ("BAAI/bge-small-en-v1.5", ""),
          "e5-small-v2": ("intfloat/e5-small-v2", "query: ")}
THRESHOLDS = [0.80, 0.85, 0.90, 0.95, 0.99]
ORDER = ["number", "unit", "role_swap", "entity", "negation", "antonym", "word_sense",
         "ctrl_contraction", "ctrl_reword", "ctrl_symmetric", "ctrl_quora_duplicate"]
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def main():
    df = pd.read_csv(ROOT / "data" / "stage1_pairs.csv")
    texts = list(dict.fromkeys(df.a.tolist() + df.b.tolist()))
    for short, (name, prefix) in MODELS.items():
        model = SentenceTransformer(name, device=DEVICE)
        emb = model.encode([prefix + t for t in texts], batch_size=128,
                           normalize_embeddings=True, show_progress_bar=False)
        idx = {t: i for i, t in enumerate(texts)}
        df[short] = (emb[df.a.map(idx)] * emb[df.b.map(idx)]).sum(axis=1)
        print("scored", short)
    df.to_csv(OUT / "stage1_scores.csv", index=False)

    rows = []
    for t in ORDER:
        g = df[df.type == t]
        for m in MODELS:
            row = {"type": t, "expect": g.expect.iloc[0], "n": len(g), "model": m,
                   "median_score": round(g[m].median(), 3)}
            for th in THRESHOLDS:
                row[f"pass@{th:.2f}"] = round((g[m] >= th).mean(), 3)
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "stage1_table.csv", index=False)

    # Safe threshold: smallest threshold keeping a type's false hits <= 5%,
    # and the share of true rewordings (clean controls) still caught there.
    clean_ctrl = df[df.type.isin(["ctrl_contraction", "ctrl_reword", "ctrl_symmetric"])]
    safe = []
    for t in ORDER[:7]:
        g = df[df.type == t]
        for m in MODELS:
            th = float(np.quantile(g[m], 0.95))
            safe.append({"type": t, "model": m, "threshold_for_5pct_false_hits": round(th, 4),
                         "clean_rewordings_still_caught": round((clean_ctrl[m] >= th).mean(), 3),
                         "quora_duplicates_still_caught": round(
                             (df[df.type == "ctrl_quora_duplicate"][m] >= th).mean(), 3)})
    safe = pd.DataFrame(safe)
    safe.to_csv(OUT / "stage1_safe_threshold.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), sharey=True)
    for ax, m in zip(axes, MODELS):
        data = [df[df.type == t][m] for t in ORDER]
        bp = ax.boxplot(data, orientation="horizontal", tick_labels=ORDER, showfliers=False, patch_artist=True)
        for patch, t in zip(bp["boxes"], ORDER):
            patch.set_facecolor("#9ecae1" if t.startswith("ctrl") else "#fcae91")
        ax.axvline(0.80, color="grey", ls=":", lw=1)
        ax.set_title(m)
        ax.set_xlabel("cosine similarity")
        ax.set_xlim(0.4, 1.0)
        ax.grid(alpha=0.3, axis="x")
    axes[0].invert_yaxis()
    fig.suptitle("Red: should NOT reuse (different answer).  Blue: should reuse (same answer).  "
                 "Dotted line: common 0.80 default")
    fig.tight_layout()
    fig.savefig(OUT / "stage1_chart.png", dpi=150)

    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(table.to_string(index=False))
        print(safe.to_string(index=False))


if __name__ == "__main__":
    main()
