"""Preview for Stage 4: can a cheap text check catch what similarity misses?

A "slot guard" runs after a similarity hit and REJECTS the hit if the two
questions disagree on any of:
  numbers   the multiset of numbers differs
  units     the set of unit words differs
  negation  the set of negation words differs (not, n't, never, no)
  antonyms  the set of words from the antonym list differs
  order     capitalised names appear in a different order
            (unless the question is symmetric, e.g. "difference between A and B")

No model is called; it is a few regexes. Run after run_stage1.py.
"""
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from build_stage1 import ANT_MAP, UNIT_MAP

ROOT = Path(__file__).parent
UNIT_WORDS = {u.lower() for u in UNIT_MAP} | {"pounds", "kg"}
ANT_WORDS = set(ANT_MAP)
NEG = re.compile(r"\b(not|no|never|none|nobody|nothing)\b|n't\b", re.I)
SYMMETRIC = re.compile(r"\b(difference|differences|compare|comparison|vs\.?|versus|between)\b", re.I)


def words(q):
    return re.findall(r"[a-z]+", q.lower())


def caps(q):
    toks = re.findall(r"\b[A-Z][\w&-]*", q)
    return [t for t in toks[1:]]  # skip sentence-initial word


def guard_blocks(a, b):
    if Counter(re.findall(r"\d+(?:\.\d+)?", a)) != Counter(re.findall(r"\d+(?:\.\d+)?", b)):
        return "numbers"
    wa, wb = words(a), words(b)
    if {w for w in wa if w in UNIT_WORDS} != {w for w in wb if w in UNIT_WORDS}:
        return "units"
    if sorted(m.group().lower() for m in NEG.finditer(a)) != \
            sorted(m.group().lower() for m in NEG.finditer(b)):
        return "negation"
    if {w for w in wa if w in ANT_WORDS} != {w for w in wb if w in ANT_WORDS}:
        return "antonyms"
    ca, cb = caps(a), caps(b)
    if Counter(ca) != Counter(cb):
        return "names"
    if ca != cb and not (SYMMETRIC.search(a) and SYMMETRIC.search(b)):
        return "order"
    return None


def main():
    df = pd.read_csv(ROOT / "results" / "stage1_scores.csv")
    df["blocked_by"] = [guard_blocks(a, b) for a, b in zip(df.a, df.b)]
    m = "all-MiniLM-L6-v2"
    rows = []
    for t, g in df.groupby("type", sort=False):
        hit = g[m] >= 0.80
        rows.append({
            "type": t, "expect": g.expect.iloc[0], "n": len(g),
            "pass@0.80 similarity only": round(hit.mean(), 3),
            "pass@0.80 + guard": round((hit & g.blocked_by.isna()).mean(), 3),
        })
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "guard_preview.csv", index=False)
    print(out.to_string(index=False))
    leaks = df[(df.expect == "miss") & (df[m] >= 0.80) & df.blocked_by.isna()]
    print("\nmisses that still get through (sample):")
    for r in leaks.sample(min(8, len(leaks)), random_state=0).itertuples():
        print(f"  [{r.type}] {r.a}  ||  {r.b}")
    wrongly = df[(df.expect == "hit") & df.blocked_by.notna()]
    print("\ncorrect reuses wrongly blocked (sample):")
    for r in wrongly.sample(min(8, len(wrongly)), random_state=0).itertuples():
        print(f"  [{r.type}, {r.blocked_by}] {r.a}  ||  {r.b}")


if __name__ == "__main__":
    main()
