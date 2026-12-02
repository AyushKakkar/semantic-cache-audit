# Stage 4: a trained verifier for semantic caches — design

Date: 2 Dec 2026 · Repo: `semantic-cache-audit` (public, github.com/AyushKakkar/semantic-cache-audit)

## Intent and why

Stages 0–1 showed the problem: a cosine-threshold cache serves wrong answers (32–60% of hits at 0.80 on
real Quora pairs), number/unit/negation/order edits pass 96–100% of the time, and a hand-written word guard
halves useful reuse on real traffic. Other public audits report the same pattern, so the audit alone is not a
strong result.

Ayush wants a **stronger result for the paper and a LinkedIn post**: show a fix that works, with one number
people can compare, and what it costs. The fix is a small trained **verifier** (a cross-encoder that reads both
questions together) that approves or rejects each candidate hit the cosine search returns.

**Headline metric:** *useful reuse at a fixed error budget* — the share of true duplicates served from cache
while at most 5% of served hits are wrong (precision ≥ 0.95 among hits). Also reported at 1% and 10%.
Plus **milliseconds per verified hit** on the M5 laptop.

## Goals

1. Train a small cross-encoder verifier on public data, on the laptop, for $0.
2. Beat every baseline on the headline metric on **real Quora traffic** (QQP validation), with test data never
   used for training or for picking thresholds.
3. Show per-type behaviour on the Stage 1 hard-case set, honestly split into edit types seen in training vs not.
4. Show it in a realistic cache setting (nearest neighbour among many stored questions, not one-to-one pairs).
5. Report latency, so "practical" is a number.
6. Produce 1–2 clear charts and a README section that the LinkedIn post can be built from.

## Non-goals

- A production library, server, or pip package.
- Larger or paid embedders / LLM judges as the verifier (an off-the-shelf reranker is a baseline only).
- Stage 2 (cacheability on WildChat) — paused, untouched.
- Multi-turn conversations, freshness, per-user isolation.

## Anti-goals (would make this a failure even if it "works")

- Any training pair, or any threshold choice, that touches the test data. Thresholds are chosen on a dev split.
- Reporting the hard-case set as if it were a fair test when the verifier was trained on the same edit rules.
  Seen-type results must be labelled as such; the honest claims come from real Quora and held-out types.
- Claiming a "first". Related work (semcache, LangCache-Embed, Synchronous Verified Semantic Caching) is cited
  and compared where possible.
- Overwriting Stage 0–1 code or results. New work goes in new files.
- Committing model weights or large data to git.

## Constraints

- Apple M5 laptop, 16 GB RAM, PyTorch MPS available. Keep any single training run under ~2 hours; the laptop
  heats up, so training must be resumable from checkpoints.
- Free, public, licence-compatible data only. QQP is non-commercial research use; PAWS is CC BY 4.0.
- Existing stack: Python venv, `sentence-transformers` 6.3, `datasets`, `pandas`, `torch` 2.15.

## Approaches considered

| | Approach | Trade-off | Decision |
|---|---|---|---|
| A | Fine-tune the embedding model with hard negatives | No extra latency, but LangCache-Embed already did this on Quora, and mean-pooled embeddings likely can't separate order swaps | Not chosen |
| **B** | **Train a small cross-encoder verifier on borderline/candidate hits** | Reads both questions jointly so it can see order and negation; adds a few ms per candidate | **Chosen by Ayush** |
| C | Learned word filter (cosine + mismatch features → small classifier) | Very cheap, interpretable; misses word sense and reworded swaps | Kept as a **baseline** inside B |

## Data

**Test (never trained on, never used to pick thresholds)**
- `qqp_validation` (40,430 pairs) — the primary, fair test.
- `stage1_pairs.csv` (2,862 pairs) — per-type breakdown. Its base questions come from QQP validation.
- `paws_test` (8,000 pairs) — adversarial look-alikes.

**Train**
- QQP train split (~364k pairs, GLUE `nyu-mll/glue` qqp `train`).
- PAWS `labeled_final` train split (~49k pairs).
- Synthetic edit pairs (~50k) made by applying the Stage 1 edit rules (reuse functions from `build_stage1.py`)
  to **QQP train questions only**: number, unit, role_swap, entity, negation, antonym as negatives;
  reword, symmetric, contraction as positives. Roughly balanced.

**Leakage rule:** drop any training pair where either question's normalised text (lowercase, stripped,
whitespace collapsed) appears anywhere in QQP validation, the Stage 1 set, or PAWS test. GLUE splits QQP by
pair, not question, so this may remove a large share of QQP train. *(Claude's call)* Accept the loss; log how
many pairs each source loses. If fewer than 150k QQP train pairs remain, stop and report before training.

**Dev splits** *(Claude's call)*: split by question (connected components of the pair graph), not by pair, so
no question is in both train and dev.
- *Training dev*: 5% of each model's training mix, used only for early stopping.
- *Threshold dev*: one shared set for **every** system (baselines and all ablations), built only from held-out
  **QQP train** pairs whose MiniLM cosine is ≥ 0.70, so it matches the live pipeline and the primary test set.
  All thresholds and τ values reported on test come from this set.

**Held-out edit types:** to make a non-circular claim on the hard-case set, train one extra model with
**role_swap and antonym edits removed** from the synthetic data, then report its Stage 1 results on those two
types as "unseen". `word_sense` (hand-written) is never generated and is always unseen.

## Verifier

- Architecture: cross-encoder, MiniLM-L6 size (~22M params), initialised from
  `cross-encoder/ms-marco-MiniLM-L6-v2`, binary output "same answer works" vs not.
- Training with `sentence-transformers` CrossEncoder, max length 128, 1–2 epochs, checkpoint every N steps.
- **Ablations** (same architecture and settings, to show what helps):
  1. QQP train only
  2. QQP + PAWS
  3. QQP + PAWS + synthetic edits (main model)
  4. Main model minus role_swap/antonym edits (held-out-type model)

## Pipeline being evaluated

1. Embed with `all-MiniLM-L6-v2` (the common default). Candidate hit if cosine ≥ a loose floor (0.70).
2. Verifier scores every candidate; serve from cache only if verifier score ≥ τ.
3. τ is chosen on the dev split for each error budget (1%, 5%, 10%) and then fixed for test.

There is **no "auto-accept above X" zone**: Stage 1 showed order swaps at 0.999 cosine.

## Baselines

1. Cosine only (MiniLM), threshold chosen on dev for each error budget.
2. Cosine + hand-written word guard (`guard_preview.guard_blocks`).
3. Learned word filter (approach C): logistic regression on cosine + mismatch flags (numbers, units,
   negation words, antonym words, capitalised-name order), trained on the same train/dev data.
4. Off-the-shelf reranker `BAAI/bge-reranker-base` as verifier, no fine-tuning (the semcache approach).
5. Off-the-shelf `cross-encoder/quora-distilroberta-base` (already trained on QQP), no fine-tuning.

**Contamination** *(Claude's call)*: baseline 5, and possibly baseline 4 and the `all-MiniLM-L6-v2` embedder,
were trained on Quora duplicate data that likely overlaps QQP validation. Keep them all, but:
- label baselines 4–5 "may have seen test pairs" in every table and chart;
- the clean comparison is against ablation 1 (QQP-train-only, same architecture, leakage-filtered) and baselines
  1–3; the PAWS test and the held-out Stage 1 types carry extra weight because no Quora model saw them;
- the embedder is shared by every system, so its contamination does not favour any one of them.

## Evaluation

**Pair setting (primary)** — on QQP validation, PAWS test and Stage 1:
- Headline: duplicates served at ≤1% / ≤5% / ≤10% wrong hits, for every system, at the threshold chosen on the
  threshold dev set. *(Claude's call)* Always print the **measured** test error next to the reuse number. If the
  dev-chosen threshold misses the budget on test by more than 1 point, flag it in the table rather than hiding
  it. If no threshold on dev reaches the budget, report "not reachable".
- Also report an oracle column (best reuse at the budget if the threshold were tuned on test), clearly labelled
  as an upper bound, so threshold transfer error is visible.
- Stage 1: share of must-miss pairs wrongly passed, per type, at the 5% operating point; seen vs unseen types
  labelled.
- 95% bootstrap confidence intervals on the headline numbers.

**Cache setting (secondary, "practical")**:
- Store all distinct `a` questions of QQP validation as the cache. Query with each `b`. Retrieve the nearest
  stored question by cosine; apply each system's rule. A served answer is correct if the retrieved question is
  labelled a duplicate of the query in QQP. *(Claude's call)* Labels are closed under transitivity (if A=B and
  B=C, then A=C, via connected components of label-1 pairs). An exact-text match after normalisation counts as
  correct. A retrieved question with no known relation to the query counts as wrong, but these "unknown" cases
  are also reported separately so readers can see how much of the error is unlabelled rather than proven wrong.
- Report served rate and wrong-served rate per system at the same dev-chosen thresholds, with and without
  exact-text matches.

**Cost**: mean and p95 milliseconds per verified candidate on MPS (batch 1 and batch 32), and candidates per
query, so total added latency per request can be stated.

## Outputs

- New scripts: `stage4_data.py` (build train/dev, leakage check), `stage4_train.py` (resumable training,
  ablation flag), `stage4_eval.py` (all systems, pair + cache settings, latency).
- `results/stage4_*.csv`, `results/stage4_chart.png` (headline bar chart: useful reuse at ≤5% wrong, by
  system), optionally a per-type chart.
- Model checkpoints in `models/` (git-ignored).
- New README section "Stage 4 — a trained verifier", including limitations.

## Done when

- All four model variants trained, all five baselines run, results tables and chart written.
- Leakage check passes (zero overlap) and is printed in the logs.
- README updated with honest framing: what's on real traffic vs synthetic, seen vs unseen types.

**Checkpoint** *(Claude's call)*: after the main model and ablation 1 are trained and scored on the pair
setting, compare them at ≤5% wrong on QQP validation, PAWS test and the held-out Stage 1 types, using point
estimates with 95% intervals shown. If the main model does not beat ablation 1 on QQP validation, pause and
report to Ayush before running the rest. That is still a publishable finding (the edit data doesn't help), but it
changes the post. Otherwise run everything else. Beating or losing to the possibly contaminated baseline 5 is
reported but does not trigger the pause.

## Left to the builder

- Exact batch size, learning rate, steps per checkpoint, and number of epochs within the time budget.
- Synthetic pair count and positive/negative balance within roughly 50k.
- Chart styling (keep it readable on a phone: large text, one message per chart).
- Bootstrap sample count.
