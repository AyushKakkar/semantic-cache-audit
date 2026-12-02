"""Stage 2: sample real first-turn questions from WildChat-1M (ODC-BY licence).

Streams the dataset (no full download) and keeps a first user message if it:
  - is English and not flagged toxic or redacted
  - is 15-600 characters (a question a cache would plausibly see)
  - looks like a question or request (ends with "?" or starts with a question/request word)
Deduplicates on normalised text, then takes a seeded random sample of 3,000.

Outputs:
  data/wildchat_sample.parquet   id, text (used locally only; do not redistribute text)
"""
import random
import re
from pathlib import Path

import pandas as pd
from datasets import load_dataset

ROOT = Path(__file__).parent
TARGET, POOL = 3000, 30000
START = re.compile(r"^(what|how|why|when|where|who|which|is|are|can|could|should|do|does|did|"
                   r"will|would|tell me|explain|give me|list|suggest|recommend|write)\b", re.I)


def main():
    ds = load_dataset("allenai/WildChat-1M", split="train", streaming=True)
    seen, pool = set(), []
    for row in ds:
        if row.get("language") != "English" or row.get("toxic") or row.get("redacted"):
            continue
        conv = row["conversation"]
        if not conv or conv[0]["role"] != "user":
            continue
        text = conv[0]["content"].strip()
        if not (15 <= len(text) <= 600) or "\n\n" in text:
            continue
        if not (text.endswith("?") or START.match(text)):
            continue
        key = re.sub(r"\W+", " ", text.lower()).strip()
        if key in seen:
            continue
        seen.add(key)
        pool.append({"id": row["conversation_hash"], "text": text})
        if len(pool) >= POOL:
            break
    random.Random(0).shuffle(pool)
    out = pd.DataFrame(pool[:TARGET])
    out.to_parquet(ROOT / "data" / "wildchat_sample.parquet")
    print(f"pool {len(pool)} -> sample {len(out)}")
    print(out.text.head(15).to_string())


if __name__ == "__main__":
    main()
