"""Non-circular check of the slot guard: real Quora pairs (stage 0 data), MiniLM at 0.80."""
from pathlib import Path
import pandas as pd, torch
from sentence_transformers import SentenceTransformer
from guard_preview import guard_blocks

ROOT = Path(__file__).parent
df = pd.read_parquet(ROOT / "data" / "qqp_validation.parquet")
texts = list(dict.fromkeys(df.a.tolist() + df.b.tolist()))
m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",
                        device="mps" if torch.backends.mps.is_available() else "cpu")
e = m.encode(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False)
i = {t: k for k, t in enumerate(texts)}
df["score"] = (e[df.a.map(i)] * e[df.b.map(i)]).sum(axis=1)
df["blocked_by"] = [guard_blocks(a, b) for a, b in zip(df.a, df.b)]
rows = []
for th in [0.80, 0.90, 0.95]:
    for name, hit in [("similarity only", df.score >= th),
                      ("similarity + guard", (df.score >= th) & df.blocked_by.isna())]:
        rows.append({"threshold": th, "rule": name,
                     "wrong share of hits": round((hit & (df.label == 0)).sum() / hit.sum(), 3),
                     "duplicates caught": round((hit & (df.label == 1)).sum() / (df.label == 1).sum(), 3),
                     "hit rate": round(hit.mean(), 3)})
out = pd.DataFrame(rows)
out.to_csv(ROOT / "results" / "guard_on_quora.csv", index=False)
print(out.to_string(index=False))
blocked = df[(df.score >= 0.80) & df.blocked_by.notna()]
print("\nwhy hits were blocked at 0.80:", blocked.groupby("blocked_by").label.agg(["count", "mean"]).rename(columns={"mean": "share_true_duplicates"}).to_string())
