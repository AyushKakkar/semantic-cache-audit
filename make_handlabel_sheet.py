"""Stage 2: make the 300-question hand-label sheet (handlabel/handlabel_300.csv).

Fill the four columns with 1 (yes) or 0 (no). Leave notes free-form.
The definitions are in handlabel/HOW_TO_LABEL.md. Label BEFORE looking at the model labels.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
(ROOT / "handlabel").mkdir(exist_ok=True)
df = pd.read_parquet(ROOT / "data" / "wildchat_sample.parquet")
sheet = df.sample(300, random_state=1)[["id", "text"]].copy()
for col in ["time_sensitive", "location_dependent", "personal", "creative", "notes"]:
    sheet[col] = ""
path = ROOT / "handlabel" / "handlabel_300.csv"
if path.exists():
    raise SystemExit(f"{path} already exists; not overwriting your labels")
sheet.to_csv(path, index=False)
print("wrote", path)
