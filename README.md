# Semantic cache audit

How often does a semantic cache for LLMs hand back an answer to a *different* question?
This repo measures it on a laptop with free, small embedding models, no API spend.

**Headline results**
- At the common 0.80 threshold, **32–60% of cache hits on real Quora pairs are wrong answers**, depending on the model.
- On a 2,862-pair hard-case set built from real questions, changes to numbers, units, negation, antonyms and
  word order pass as hits **96–100% of the time** on all three models. Order swaps ("A to B" vs "B to A") still
  pass **96% of the time at 0.99**. No threshold fixes this.
- A simple word-check guard looks perfect on the hard-case set but, on real Quora traffic, **halves useful reuse
  while removing only a few wrong hits**.
- **A trained verifier fixes most of it (Stage 4).** At ≤5% wrong answers, a plain cosine cache serves no
  duplicates at all. A leak-free 82M cross-encoder trained on a laptop serves 22% on real Quora and 73% on PAWS
  look-alikes, and blocks 100% of the number, unit, negation and swap traps. The popular
  `quora-distilroberta` model scores higher on Quora, but it had trained on 67% of those test pairs, and it
  gets 49% of PAWS look-alikes wrong.

Stages: 0 reproduce published numbers · 1 hard-case test set · 2 cacheability labels on real chat (in progress)
· 4 trained verifier.
See [Related work](#related-work) for other audits of the same problem.

Setup: `python -m venv .venv && .venv/bin/pip install -r requirements.txt`

---

## Stage 0 — reproduce

Question: if a cache returns a stored answer whenever cosine similarity ≥ a threshold,
how often is the returned answer for a *different* question?

Setup (13 Nov 2026, Apple M5 laptop, no API costs):
- **Data:** QQP validation (40,430 real Quora pairs, 37% true duplicates) and PAWS test
  (8,000 adversarial pairs: same words, swapped meaning, 44% true paraphrases).
- **Models:** `all-MiniLM-L6-v2` (the common GPTCache/tutorial default), `bge-small-en-v1.5`, `e5-small-v2`.
- **Rule:** pair (a, b) = "a is cached, b arrives". A hit on a non-duplicate pair is a false hit.

Run it: `.venv/bin/python download_data.py && .venv/bin/python run_stage0.py`
(about 20 minutes the first time, mostly model downloads). Outputs are in `results/`.

## Results at the common 0.80 default

| Data | Model | Hit rate | Wrong answers among hits | Duplicates caught |
|---|---|---|---|---|
| Quora | all-MiniLM-L6-v2 | 41% | **32%** | 77% |
| Quora | bge-small-en-v1.5 | 58% | **40%** | 94% |
| Quora | e5-small-v2 | 92% | **60%** | 100% |
| PAWS | all three | 98–100% | **56%** (= every non-paraphrase) | 99–100% |

Even at 0.99, 6–8% of Quora hits are wrong, while only 4–12% of duplicates are caught.

![chart](results/stage0_chart.png)

## Does it match published results?

| Published claim | Our number | Verdict |
|---|---|---|
| LangCache-Embed: off-the-shelf model ≈ 64% precision on Quora | 60–68% at 0.80 (MiniLM, bge) | **Reproduced** (same ballpark; their threshold isn't stated in our notes) |
| Kulkarni et al.: raw hit rates 51–60% at a loose MiniLM threshold | 58% at 0.70 | **Consistent** |
| Kulkarni et al.: thresholds don't transfer between encoders | e5 hits 92% of all pairs at 0.80, MiniLM 41% | **Strongly reproduced** |
| Ensemble paper: 92% duplicates caught, 85% non-duplicates rejected at 0.80 | MiniLM-L6 alone: 77% / 79% | **Lower, as expected** — theirs is a trained ensemble on a balanced set |
| TweakLLM: ~90% precision at 0.70 on Quora | 49–60% | **Not reproducible** — their pairs were hand-picked for similarity |
| semantic-router #2691: negation/antonym pairs pass at 0.80 | PAWS swap pairs pass at 0.80–0.95 for all models | **Consistent** |

## What the false hits look like (MiniLM, score ≈ 0.997–1.0)

- "born during a trip from **Melbourne to Sydney**" vs "from **Sydney to Melbourne**"
- "**1st** century BC to **2nd** century AD" vs "**2nd** century BC to **1st** century AD"
- "shifts from **Tirupur to Chennai**" vs "from **Chennai to Tirupur**" (Quora)
- "greater for **horizontal** than **vertical**" vs the reverse

Direction, order and number swaps score as *identical*. This is exactly Stage 1's target
(numbers, units, names, roles); no threshold can fix it.

## Caveats

- QQP labels are noisy: some pairs labelled "different" are real paraphrases
  (e.g. "How can I analyze a short story?" vs "How do I analyze…"), so the Quora wrong-hit
  share is somewhat overstated. Stage 1 needs hand-checked pairs.
- Exact-duplicate pairs labelled "different": 1 in QQP, 4 in PAWS — negligible.
- "Wrong among hits" depends on how many look-alikes arrive. On real chat traffic the mix differs.
- Pairs ≠ a live cache: here each query is compared with one candidate, not the nearest of many.
  A real cache with many entries has *more* chances for a false nearest neighbour.

---

# Stage 1 — hard-case test set

Run: `.venv/bin/python build_stage1.py && .venv/bin/python run_stage1.py && .venv/bin/python guard_preview.py && .venv/bin/python guard_on_quora.py`
(about 2 minutes once models are downloaded).

## How the set is built

2,862 pairs, in `data/stage1_pairs.csv`. Most are **one controlled edit to a real Quora question**, so the
label comes from the edit, not from noisy crowd labels:

| Type | Example edit | Should the cache reuse? | n |
|---|---|---|---|
| number | "6 weeks early" → "3 weeks early" | No | 300 |
| unit | "in 5 months" → "in 5 years" | No | 300 |
| role_swap | "send money from the Philippines to the US" → "from the US to the Philippines" | No | 159 |
| entity | "service center in India" → "in Nepal" | No | 300 |
| negation | "Why is school so boring?" → "Why isn't…" | No | 300 |
| antonym | "best books on leadership" → "worst books…" | No | 300 |
| word_sense | "How do I kill a Python process?" vs "kill a python snake" (hand-written) | No | 60 |
| ctrl_reword | "How do I" → "How can I" | Yes | 300 |
| ctrl_symmetric | "difference between A and B" → "B and A" | Yes | 300 |
| ctrl_contraction | "What is" → "What's" | Yes | 283 |
| ctrl_quora_duplicate | real Quora duplicates (noisy labels) | Yes | 300 |

**Checking:** I read 12 random pairs per type and fixed three faulty rules. Role swaps sometimes produced
garbled sentences, so I restricted them to clean patterns. "pounds" can mean money, so I dropped the
pounds↔kg swap. Small number changes like 389→390 could share an answer, so only ×10, ×2 and ÷2 are used.
A few odd-but-valid pairs remain, such as "Quora Top Writers" → "Microsoft Top Writers". The 60 `word_sense`
pairs were written by hand.

## Results: share of pairs that pass as a cache hit

| Type (should NOT reuse) | MiniLM @0.80 | bge @0.80 | e5 @0.80 | MiniLM @0.95 | MiniLM @0.99 |
|---|---|---|---|---|---|
| number | 98% | 99% | 100% | 58% | 14% |
| unit | 100% | 100% | 100% | 78% | 19% |
| **role_swap** | **100%** | **100%** | **100%** | **100%** | **96%** |
| entity | 50% | 86% | 100% | 4% | 0% |
| negation | 100% | 100% | 100% | 93% | 14% |
| antonym | 96% | 96% | 100% | 35% | 5% |
| word_sense | 8% | 18% | 100% | 0% | 0% |

![stage 1 chart](results/stage1_chart.png)

**No threshold fixes it.** These are the thresholds you would need to keep false hits at or below 5%
(`results/stage1_safe_threshold.csv`):

| Type | Threshold needed | Real Quora duplicates still caught |
|---|---|---|
| role_swap | 0.999+ | **0%** |
| number, unit, negation | 0.993–0.998 | 2–5% |
| antonym | 0.986–0.995 | 5–10% |
| entity | 0.94–0.98 | 19–26% |

Swapping the order ("A to B" vs "B to A") is invisible to all three models: the scores are 0.996–0.999,
the same as a pure rewording. Small embedding models behave close to a bag of words here.

**Surprises:**
- Word-sense confusion is the *easiest* type for MiniLM and bge, though my hand-written pairs differ in more
  words than a one-word edit does, so this flatters the models.
- e5-small passes **everything** at 0.80, so a threshold tuned for one model is meaningless for another.

## Can a cheap word check fix it? (preview for Stage 4)

`guard_preview.py` rejects a hit when the two questions disagree on numbers, unit words, negation words,
antonym-list words, or the order of capitalised names (symmetric "difference between" questions are exempt).
It calls no model.

- **On the hard-case set:** false hits fall to 0% for every type except role_swap, which drops to 27%
  because lowercase "convert X to Y" isn't checked. It almost never blocks clean rewordings. ⚠ This is
  **partly circular**: the guard checks for exactly the kinds of edits used to build the set.
- **On real Quora pairs (the fair test, MiniLM @0.80):**

| Rule | Wrong share of hits | Duplicates caught |
|---|---|---|
| Similarity only | 31.7% | 76.7% |
| Similarity + guard | 27.6% | 36.5% |

The naive guard **halves useful reuse while removing only a few wrong hits**. Among the hits it blocked,
53–82% were real duplicates. People reword naturally ("best" vs "better", "GSoC" vs "GSoC 2017", different
capitalisation), and most Quora false hits are different topics, not slot swaps.

## What Stage 1 establishes

1. **A clean, reproducible finding:** number, unit, negation, antonym and order changes pass a 0.80 cache
   96–100% of the time on all three models, and order swaps pass even at 0.99. Other audits report the same
   pattern (see [Related work](#related-work)); this set adds scale (2,862 pairs from controlled edits to real
   questions) and the threshold each type would need, with how much real reuse survives at it.
2. **Thresholds can't solve it**, so this is a structural limit of single-vector similarity, not a tuning
   problem.
3. **A naive word guard isn't the answer either.** The real research problem for Stage 4 is a guard that
   catches slot changes without blocking natural rewording. Possible routes:
   - compare only slots present in both questions;
   - normalise case and word forms;
   - fall back to a small cross-encoder or NLI model only for borderline pairs.

## Stage 1 caveats

- The edited pairs are synthetic, even though their base questions are real. In real traffic, swaps like
  these are rarer than ordinary paraphrases, so these rates show *vulnerability*, not how often it happens.
- Only small models were tested (22–33M parameters). Larger embedders such as OpenAI's or Cohere's may do
  better; that needs API spend.
- Pairs are compared one-to-one, not as the nearest match among a large live cache.
- Quora duplicate labels are noisy, so "duplicates caught" is approximate.

# Stage 4 — a trained verifier

Stages 0–1 show the problem; Stage 4 measures a fix. The cache still finds its nearest stored question with
MiniLM cosine, but any candidate above a loose floor (0.70) goes to a small **cross-encoder verifier** that
reads both questions together and decides whether the stored answer fits. There is no "auto-accept" zone,
because Stage 1 found order swaps at 0.999 cosine.

**The metric:** the share of true duplicates served from cache while at most 5% of served answers are wrong
(also 1% and 10%). Every threshold is chosen on a separate dev set built from held-out QQP *train* pairs, then
fixed for test. The test error is always printed next to the result, so a threshold that doesn't transfer is
visible.

![stage 4 chart](results/stage4_chart.png)

## Data and training (laptop, $0)

- **Training data:** QQP train, PAWS train and ~50k synthetic edit pairs. The edits use the Stage 1 rules
  (number, unit, entity, negation, antonym and role swap as negatives; reword, reorder and contraction as
  positives), applied to QQP *train* questions only.
- **Leakage removed:** any training pair sharing a normalised question with any test set is dropped (QQP train
  falls from 364k to 259k pairs). Dev splits are made by connected question groups, so no question is in two
  splits. The overlap check prints 0.
- **Models:** each is a cross-encoder trained with binary cross-entropy at max length 128 on Apple MPS.
  - **small:** MiniLM-L6 (22M), starting from `ms-marco-MiniLM-L6-v2`, 1 epoch.
  - **same size:** DistilRoBERTa (82M), starting from plain `distilroberta-base`, 2 epochs (~6 h on an M5).
- **Ablations (small model):** QQP only · + PAWS · + edits (main) · main without role-swap/antonym edits
  (held-out).

## Results (QQP validation, ≤5% wrong)

| System | Duplicates served | Measured wrong | May have seen test |
|---|---|---|---|
| Cosine threshold | can't reach 5% | — | |
| Off-the-shelf reranker (`bge-reranker-base`) | can't reach 5% | — | maybe |
| Hand-written word guard | 3.1% | 5.5% | |
| Learned word filter | 3.9% | 6.1% | |
| Verifier, small, QQP only | 10.3% | 4.0% | |
| Verifier, small, + PAWS | 15.0% | 4.9% | |
| Verifier, small, main | 14.8% [14.2, 15.4] | 5.4% | |
| **Verifier, same size (82M)** | **22.4%** [21.7, 23.1] | **4.4%** | |
| `quora-distilroberta-base` (82M) | 57.6% | 3.9% | **yes, 67% of pairs** |

**Contamination check** (`stage4_contamination.py`): `cross-encoder/quora-distilroberta-base` was trained on
the Quora IR split. **67% of our QQP test pairs are in its training set**, or 75% with its dev set. On the
9,976 pairs it never saw (`stage4_unseen.py`) it serves 45% of duplicates but at **7.5% wrong**, over budget.
Our 82M verifier serves 23% at 4.3% wrong. So part of its lead is leakage and part is real. On ordinary Quora
traffic it is still ahead.

**Where the trained verifier wins** is on questions that look the same but mean something different:

- **PAWS look-alikes:** 73% of duplicates served at 6.8% wrong. `quora-distilroberta` serves 47% at 49% wrong,
  and the word filter 40% at 32% wrong.
- **Stage 1 traps:** both verifiers serve **0%** of number, unit, negation, entity, antonym, role-swap and
  word-sense edits, and 99–100% of harmless rewrites. `quora-distilroberta` still serves 5–12% of the traps.

![stage 4 per-type chart](results/stage4_types_chart.png)

**Unseen edit types:** a model trained without antonym and role-swap edits still blocks 100% of antonyms and
100% of word-sense changes, but only 75% of role swaps. That is the same as the hand-written guard, so order
swaps need training examples.

## In a live cache

Every distinct question in QQP validation is stored; each other question queries its nearest neighbour. The
thresholds are the same as above (≤5% on dev).

| System | Queries served | Served but not labelled duplicate | …of which never labelled either way |
|---|---|---|---|
| Cosine | 0% | — | — |
| Word guard | 8.4% | 3.0% | 74% |
| Word filter | 8.9% | 3.8% | 72% |
| Verifier, small | 13.1% | 11.2% | 80% |
| **Verifier, 82M** | **15.4%** | 14.2% | 84% |
| `quora-distilroberta` | 28.1% | 20.5% | 89% |

Exact-text matches count as correct. QQP only labels some pairs, so most "wrong" serves here are pairs nobody
labelled, not pairs proven wrong. Read these as upper bounds on error. `results/stage4_cache.csv` also has
the numbers without exact matches.

## Cost

| Model | ms per candidate, batch 32 | batch 1 |
|---|---|---|
| Verifier, small (22M) | 0.8 | 3.9 |
| Verifier, 82M | 3.0 | 5.6 |
| `quora-distilroberta` (82M) | 2.1 | 4.5 |
| `bge-reranker-base` | 5.6 | 9.0 |

These are on Apple M5 MPS. Only about 0.7 candidates per query clear the 0.70 floor, so the verifier adds a few
milliseconds per request. The two 82M models have the same architecture. Ours was timed right after a 6-hour run on a hot laptop,
so some of the 2.1 vs 3.0 ms gap may be throttling. This was not re-measured.

## Reproduce

```bash
.venv/bin/python stage4_data.py                      # build leak-free splits (prints overlap = 0)
.venv/bin/python stage4_train.py --variant main      # also: qqp, qqp_paws, heldout; resumable
.venv/bin/python stage4_train.py --variant main --base distilroberta-base --name main_drb --lr 3e-5 --epochs 2
.venv/bin/python stage4_eval.py pairs --systems cosine,guard,wordfilter,bge_reranker,quora_ce,verifier:main,verifier:main_drb
.venv/bin/python stage4_eval.py cache
.venv/bin/python stage4_latency.py
.venv/bin/python stage4_contamination.py             # needs the quora-IR zip in data/external/quora_ir/x
.venv/bin/python stage4_unseen.py
.venv/bin/python stage4_chart.py
```

Model weights and generated data are not committed. Tests: `.venv/bin/pytest -q`.

## Stage 4 limitations

- **Synthetic edits.** The trap pairs come from the same rules the main model was trained on, so the per-type
  results are seen-type results except where marked. The fair claims rest on QQP validation, PAWS and the
  held-out types.
- **QQP labels are noisy and incomplete.** This affects the dev thresholds, the test reuse and especially the
  live-cache "wrong" counts.
- **A wide gap between 5% and 10%.** Reuse jumps from 22% to 48% (82M) between the 5% and 10% budgets. The
  operating point matters a lot, and a deployment should tune it on its own traffic.
- **One dataset family.** Quora questions are short and single-turn. Chat prompts, multi-turn context and
  per-user answers are not tested.
- **The embedder may have seen Quora.** `all-MiniLM-L6-v2` was trained on data that likely includes Quora. It
  is shared by every system, so it doesn't favour one.

---

## Stage 2 (in progress)

Cacheability labels on real chat: is a question timeless, time-sensitive, location-dependent or personal?
Two labelling methods run on a free local model (Qwen3 8B via Ollama, `label_stage2.py`): asking the model to
classify directly, and *probing* (answer the question under a changed date, city or user, then judge whether the
answer changed). Both are scored against 300 hand labels (`handlabel/label_app.py`).

Data is a 3,000-question sample of first turns from [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M)
(ODC-BY), drawn by `sample_wildchat.py`. These are real people's messages, so this repo will publish row IDs and
labels only, never the raw text.

## Related work

The core finding (small embedders treat negation, swaps and number changes as "the same question") has been
reported independently. Worth reading alongside this repo:

- [lavanyaneela/semantic-cache-audit](https://github.com/lavanyaneela/semantic-cache-audit): 320 adversarial
  near-miss pairs; on MiniLM no threshold caches true paraphrases without also serving wrong answers.
- [SandroAugusto/semantic-cache-false-hits](https://github.com/SandroAugusto/semantic-cache-false-hits): antonym,
  negation and entity-swap pairs score above real paraphrases on several embedders.
- [mytholog/semcache](https://github.com/mytholog/semcache): cosine retrieval plus a cross-encoder or LLM verifier
  cuts false hits from 37% to under 3%.
- [ALEE](https://arxiv.org/abs/2607.00171): minimal-pair evaluation of embeddings (negation, role swap, antonym).
- [Synchronous Verified Semantic Caching](https://arxiv.org/abs/2611.40702): 11–34% wrong answers at loose
  thresholds; a synchronous verifier recovers hit rate.
- [vCache](https://arxiv.org/abs/2502.03771), [Kulkarni et al.](https://arxiv.org/abs/2608.20280),
  [LangCache-Embed](https://arxiv.org/abs/2504.02268): the published numbers Stage 0 checks against.

Where this repo differs: label-by-construction pairs at larger scale, three models side by side, the per-type
threshold table, and the real-traffic test showing a naive guard costs more reuse than it saves.
Stage 4 adds a leak-free trained verifier with dev-chosen thresholds, a contamination check on the
most-used Quora cross-encoder, and results on pairs it never saw.

## Licence

Code is MIT. Pair files derived from QQP and PAWS keep those datasets' terms (see `LICENSE`).
