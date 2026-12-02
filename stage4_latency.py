"""Stage 4 latency: milliseconds each cross-encoder adds per verified cache candidate (MPS).

mean_candidates_per_query: the cache is the distinct normalised `a` texts of the test
set; for each `b` we take its single nearest cached question by MiniLM cosine (exact
matches included). The pipeline verifies only that nearest neighbour, so the mean
number of candidates >= FLOOR (0.70) a verifier must score per query equals the share
of queries whose nearest neighbour has cosine >= 0.70. Reported on every row.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from stage4.cache_eval import nearest
from stage4.data import norm
from stage4.systems import CE_NAMES, FLOOR, embed

ROOT = Path(__file__).resolve().parent
COLS = ["system", "batch_size", "mean_ms_per_candidate", "p95_ms_per_candidate",
        "mean_candidates_per_query"]
BATCHES = (1, 32)


def candidates_per_query(df: pd.DataFrame) -> float:
    cache = sorted({norm(t) for t in df["a"]})
    _, cos = nearest(list(df["b"]), cache, embed, exclude_exact=False)
    return float((cos >= FLOOR).mean())


def _sync(device):
    if device == "mps":
        import torch
        torch.mps.synchronize()


def time_system(model, pairs, batch, warmup, device):
    import torch
    kw = dict(activation_fn=torch.nn.Identity(), show_progress_bar=False)
    for i in range(warmup):
        model.predict(pairs[i % len(pairs):][:batch], batch_size=batch, **kw)
    _sync(device)
    per = []
    for s in range(0, len(pairs), batch):
        chunk = pairs[s:s + batch]
        _sync(device)
        t0 = time.perf_counter()
        model.predict(chunk, batch_size=batch, **kw)
        _sync(device)
        per.append((time.perf_counter() - t0) * 1000 / len(chunk))
    return float(np.mean(per)), float(np.percentile(per, 95))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="bge_reranker,quora_ce,verifier:main")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--out", default=str(ROOT / "results/stage4_latency.csv"))
    ap.add_argument("--data", default=str(ROOT / "data/stage4/test_qqp.parquet"))
    ap.add_argument("--models-dir", default=str(ROOT / "models"))
    ap.add_argument("--warmup", type=int, default=20)
    args = ap.parse_args(argv)

    import torch
    from sentence_transformers import CrossEncoder
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    df = pd.read_parquet(args.data)
    cpq = candidates_per_query(df)
    pairs = list(zip(df["a"].iloc[:args.n], df["b"].iloc[:args.n]))

    rows = []
    for system in [s.strip() for s in args.systems.split(",") if s.strip()]:
        if system.startswith("verifier:"):
            path = Path(args.models_dir) / system.split(":", 1)[1] / "final"
            if not path.exists():
                print(f"WARNING: skipping {system}: {path} missing")
                continue
            path = str(path)
        else:
            path = CE_NAMES[system]
        model = CrossEncoder(path, device=device)
        for batch in BATCHES:
            mean, p95 = time_system(model, pairs, batch, args.warmup, device)
            rows.append(dict(system=system, batch_size=batch, mean_ms_per_candidate=mean,
                             p95_ms_per_candidate=p95, mean_candidates_per_query=cpq))
        del model
    out = pd.DataFrame(rows, columns=COLS)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.to_string(index=False))
    return out


if __name__ == "__main__":
    main()
