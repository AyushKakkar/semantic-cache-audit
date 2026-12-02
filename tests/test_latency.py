import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

import stage4_latency

COLS = ["system", "batch_size", "mean_ms_per_candidate", "p95_ms_per_candidate",
        "mean_candidates_per_query"]


def fake_embed(texts):
    out = []
    for t in texts:
        v = np.zeros(64, dtype=np.float32)
        for w in str(t).lower().split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
        out.append(v / (np.linalg.norm(v) or 1))
    return np.stack(out) if out else np.zeros((0, 64), dtype=np.float32)


def test_latency_smoke(tiny_model_path, tmp_path, monkeypatch):
    monkeypatch.setattr(stage4_latency, "embed", fake_embed)
    rows = [(f"how do i learn topic {i} fast", f"how can i learn topic {i} quickly", i % 2)
            for i in range(60)]
    data = tmp_path / "t.parquet"
    pd.DataFrame(rows, columns=["a", "b", "label"]).to_parquet(data)
    out = tmp_path / "lat.csv"
    models_dir = Path(tiny_model_path).parent.parent
    stage4_latency.main(["--systems", "verifier:main", "--n", "40", "--out", str(out),
                         "--data", str(data), "--models-dir", str(models_dir), "--warmup", "2"])
    df = pd.read_csv(out)
    assert list(df.columns) == COLS
    assert len(df) == 2 and sorted(df["batch_size"]) == [1, 32]
    assert (df["mean_ms_per_candidate"] > 0).all()
    assert df["mean_candidates_per_query"].between(0, 1).all()
