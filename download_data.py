"""Stage 0: download public labelled question-pair datasets into data/.

- QQP (Quora Question Pairs, GLUE validation split): real user questions,
  label 1 = same question, 0 = different.
- PAWS (labeled_final test split): adversarial pairs with high word overlap,
  e.g. swapped entities, where many label-0 pairs look nearly identical.
"""
from pathlib import Path

from datasets import load_dataset

OUT = Path(__file__).parent / "data"
OUT.mkdir(exist_ok=True)

qqp = load_dataset("nyu-mll/glue", "qqp", split="validation").to_pandas()
qqp = qqp.rename(columns={"question1": "a", "question2": "b"})[["a", "b", "label"]]
qqp.to_parquet(OUT / "qqp_validation.parquet")
print("QQP", len(qqp), qqp.label.value_counts().to_dict())

paws = load_dataset("google-research-datasets/paws", "labeled_final", split="test").to_pandas()
paws = paws.rename(columns={"sentence1": "a", "sentence2": "b"})[["a", "b", "label"]]
paws.to_parquet(OUT / "paws_test.parquet")
print("PAWS", len(paws), paws.label.value_counts().to_dict())
