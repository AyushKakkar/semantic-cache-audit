# Stage 4 Trained Verifier Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train a small cross-encoder that verifies semantic-cache hits, and measure how much correct reuse it keeps at a fixed wrong-answer budget against five baselines, in pair and live-cache settings, with latency.

**Architecture:** Library code in a new `stage4/` package (data prep, metrics, scoring systems, cache simulation), driven by thin top-level scripts that follow the repo's existing `stage*_*.py` pattern. Every system is reduced to one function that turns (question pairs + cosine) into a score, where rejected candidates get `-inf`, so a single threshold routine serves all of them.

**Tech Stack:** Python 3 venv, `sentence-transformers` 6.3 (CrossEncoder + CrossEncoderTrainer), `torch` 2.15 on MPS, `datasets`, `pandas`, `scikit-learn` 1.9, `matplotlib`, `pytest` (new).

**Spec:** `docs/superpowers/specs/2026-12-02-cache-verifier-design.md`

## Global Constraints

- Test data (QQP validation, `data/stage1_pairs.csv`, PAWS test) is never trained on and never used to choose a threshold. Oracle numbers are labelled "upper bound".
- Thresholds for every system come from one shared threshold-dev set: held-out QQP train pairs with MiniLM cosine ≥ 0.70.
- Candidate floor: MiniLM (`sentence-transformers/all-MiniLM-L6-v2`) cosine ≥ 0.70. No auto-accept zone.
- Error budgets: 0.01, 0.05, 0.10. Headline is 0.05.
- Verifier: init from `cross-encoder/ms-marco-MiniLM-L6-v2`, max length 128, 1–2 epochs, resumable checkpoints, each run under ~2 hours.
- Leakage: normalise text (lowercase, strip, collapse whitespace); drop any train pair with a question in any test set. If fewer than **150,000** QQP train pairs remain, stop and report before training.
- Splits are by question (connected components of the pair graph), never by pair.
- Baselines 4 (`BAAI/bge-reranker-base`) and 5 (`cross-encoder/quora-distilroberta-base`) are labelled "may have seen test pairs" everywhere they appear.
- Held-out-type model excludes edit types `role_swap` and `antonym`. `word_sense` is always unseen.
- No paid APIs. Do not modify Stage 0–2 scripts or results. `models/` is git-ignored; never commit weights or `data/stage4/`.
- Charts readable on a phone: large text, one message per chart.

## Review Focus

1. QQP rows with empty or missing question text — expect them dropped during data build, never crashing encoding or training.
2. A system that cannot reach a budget on dev (e.g. cosine at 1%) — expect "not reachable" in the table, not an exception or a misleading 0.
3. Training interrupted (Ctrl+C or overheating) — expect a rerun of the same command to resume from the latest checkpoint, not restart.
4. The same test question appearing in train with different case or spacing — expect the leakage filter to catch it.
5. Many tied scores at the threshold (cosine 1.0 exact repeats; `-inf` rejects) — expect deterministic thresholds and stats, with `-inf` never counted as served.

---

### Task 1: Test harness and metrics

**Files:**
- Create: `stage4/__init__.py` (empty), `stage4/metrics.py`, `tests/test_metrics.py`, `tests/conftest.py` (adds repo root to `sys.path`)
- Modify: `requirements.txt` (add `pytest`, `scikit-learn==1.9.1`)

**Interfaces:**
- Produces:
  - `choose_threshold(scores: np.ndarray, labels: np.ndarray, budget: float, min_hits: int = 20) -> float | None` — threshold giving the most true duplicates served while wrong share among served ≤ budget; `None` if unreachable. Served means `score >= t` and score is finite.
  - `served_stats(scores, labels, t: float | None) -> dict` with keys `served` (int), `wrong_share` (float), `reuse` (true positives served / all positives). `t=None` → all zeros, `reuse=None`.
  - `bootstrap_ci(scores, labels, t, n: int = 1000, seed: int = 0) -> tuple[float, float]` — 95% interval of `reuse`, resampling pairs.

- [ ] **Step 1: Install pytest** — `.venv/bin/pip install pytest` and add it to `requirements.txt`. Expected: `.venv/bin/pytest --version` prints a version.
- [ ] **Step 2: Write failing tests**

```python
def test_choose_threshold_meets_budget():
    s = np.array([.99,.98,.97,.96,.95,.90,.80,.70]*5); y = np.array([1,1,1,1,0,1,0,0]*5)
    t = choose_threshold(s, y, 0.05, min_hits=1)
    assert t == pytest.approx(.96) and served_stats(s, y, t)["wrong_share"] == 0

def test_unreachable_budget_returns_none():
    s = np.linspace(.7, 1, 100); y = np.zeros(100, int)
    assert choose_threshold(s, y, 0.05) is None
    assert served_stats(s, y, None)["reuse"] is None

def test_neg_inf_never_served():
    s = np.array([-np.inf]*10 + [.9]*30); y = np.array([1]*10 + [1]*30)
    st = served_stats(s, y, choose_threshold(s, y, 0.05))
    assert st["served"] == 30 and st["reuse"] == pytest.approx(30/40)

def test_ties_are_deterministic():
    s = np.ones(50); y = np.array([1]*48 + [0]*2)
    assert choose_threshold(s, y, 0.05) == choose_threshold(s[::-1], y[::-1], 0.05) == 1.0

def test_bootstrap_ci_brackets_point():
    rng = np.random.default_rng(0); s = rng.random(2000); y = (s + rng.normal(0,.2,2000) > .5).astype(int)
    t = choose_threshold(s, y, .10); lo, hi = bootstrap_ci(s, y, t, n=200)
    assert lo <= served_stats(s, y, t)["reuse"] <= hi
```

- [ ] **Step 3: Run** `.venv/bin/pytest tests/test_metrics.py -v`. Expected: FAIL (module not found).
- [ ] **Step 4: Implement `stage4/metrics.py`** — sort finite scores descending, sweep cumulative TP/FP over unique score values, keep the lowest threshold meeting the budget with ≥ `min_hits` served.
- [ ] **Step 5: Run tests.** Expected: 5 passed.
- [ ] **Step 6: Commit** — `git add stage4 tests requirements.txt && git commit -m "stage4: metrics for reuse at an error budget"`

---

### Task 2: Data preparation with leakage control

**Files:**
- Create: `stage4/data.py`, `stage4_data.py`, `tests/test_data.py`

**Interfaces:**
- Consumes: `build_stage1.RULES` (`dict[type -> (fn(q) -> str|None, "hit"|"miss")]`).
- Produces (`stage4/data.py`):
  - `norm(text: str) -> str`
  - `clean(df: pd.DataFrame) -> pd.DataFrame` — drops rows where `a` or `b` is missing or empty after strip.
  - `components(df) -> np.ndarray` — component id per row, union-find on `norm(a)`, `norm(b)`.
  - `split_by_component(df, frac: float, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]` (rest, held-out)
  - `drop_leaked(df, forbidden: set[str]) -> pd.DataFrame` — `forbidden` holds normalised texts.
  - `make_edits(questions: list[str], n: int, exclude: frozenset[str] = frozenset(), seed: int = 0) -> pd.DataFrame` — columns `a, b, label, type, source="edit"`; `label` 1 for `"hit"` rules, 0 for `"miss"`; round-robin over allowed types so counts are roughly balanced.
- Produces (files in `data/stage4/`, all with columns `a, b, label, source`, plus `type` for edits):
  - `qqp_train.parquet`, `paws_train.parquet`, `edits_all.parquet`, `edits_heldout.parquet` (no role_swap/antonym), `threshold_dev.parquet` (with a `cos` column), `leakage_report.json` (rows before/after per source, overlap count after filtering = 0).
  - Test files with a unified schema: `test_qqp.parquet`, `test_paws.parquet`, `test_stage1.parquet` (`label` = 1 if `expect=="hit"`, keep `type`).

- [ ] **Step 1: Write failing tests**

```python
def test_norm_catches_case_and_spacing():
    assert norm("  How do I  learn Python? ") == norm("how do i learn python?")

def test_clean_drops_empty_and_missing():
    df = pd.DataFrame({"a": ["q1", "", None, "q4"], "b": ["x", "y", "z", " "], "label": [1,0,0,1]})
    assert list(clean(df).a) == ["q1"]

def test_drop_leaked_uses_normalised_text():
    df = pd.DataFrame({"a": ["What IS AI?", "Fine q"], "b": ["other", "ok"], "label": [0, 1]})
    assert len(drop_leaked(df, {norm("what is ai?")})) == 1

def test_split_by_component_shares_no_question():
    df = pd.DataFrame({"a": list("abcdefgh")*3, "b": list("bcdefgha")*3, "label": [1]*24})
    df2 = pd.DataFrame({"a": [f"q{i}" for i in range(200)], "b": [f"r{i}" for i in range(200)], "label": [0]*200})
    rest, held = split_by_component(pd.concat([df, df2]), 0.1)
    qs = lambda d: set(map(norm, d.a)) | set(map(norm, d.b))
    assert not (qs(rest) & qs(held)) and len(held) > 0

def test_make_edits_excludes_types_and_labels_correctly():
    qs = ["How do I lose 10 kg in 2 months?", "Why is Python better than Java?",
          "What is the best way to travel from Delhi to Mumbai?"] * 50
    e = make_edits(qs, 60, exclude=frozenset({"role_swap", "antonym"}))
    assert not set(e.type) & {"role_swap", "antonym"}
    assert set(e[e.type.str.startswith("ctrl_")].label) <= {1} and set(e[~e.type.str.startswith("ctrl_")].label) <= {0}
```

- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_data.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `stage4/data.py`.**
- [ ] **Step 4: Run tests.** Expected: 5 passed.
- [ ] **Step 5: Implement `stage4_data.py`** — load GLUE QQP `train`, PAWS `labeled_final` `train`, and the three test sets; `clean` everything; build `forbidden` from all test questions; `drop_leaked`; check the 150k floor (exit non-zero with a message if below); hold out 5% of QQP-train components as threshold-dev and add MiniLM `cos`, keeping rows with `cos >= 0.70`; `make_edits` from remaining QQP-train questions (n=50,000 for `edits_all`, the same seed and n for `edits_heldout`); write the files and `leakage_report.json`.
- [ ] **Step 6: Run** `.venv/bin/python stage4_data.py`. Expected: prints per-source counts, `overlap after filter: 0`, and QQP train ≥ 150,000 (otherwise stop and report to Ayush).
- [ ] **Step 7: Commit** — `git add stage4/data.py stage4_data.py tests/test_data.py && git commit -m "stage4: leakage-controlled train/dev/test data"`

---

### Task 3: Resumable verifier training

**Files:**
- Create: `stage4_train.py`, `tests/test_train_smoke.py`

**Interfaces:**
- Consumes: Task 2 parquet files; `split_by_component` for the 5% training-dev.
- Produces: `models/<variant>/final/` (a `CrossEncoder`-loadable directory) and `models/<variant>/checkpoint-*`. CLI: `stage4_train.py --variant {qqp,qqp_paws,main,heldout} [--max-steps N] [--epochs E] [--out models]`.
  - `qqp` = qqp_train; `qqp_paws` = + paws_train; `main` = + edits_all; `heldout` = + edits_heldout.

- [ ] **Step 1: Write the failing smoke test** — `test_train_resumes(tmp_path)`: run the script on `--variant main --max-steps 4` with an env var `STAGE4_TINY=200` that subsamples each source to 200 rows and saves every 2 steps; assert `final/` loads with `CrossEncoder(...)` and `.predict([("a","b")])` returns a float. Then delete `final/`, rerun with `--max-steps 6`, and assert the log contains `Resuming from` and a `checkpoint-` path.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_train_smoke.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `stage4_train.py`** — `CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", num_labels=1, max_length=128)`, `BinaryCrossEntropyLoss`, `CrossEncoderTrainer` on MPS, eval on the 5% training-dev, `resume_from_checkpoint` = latest `checkpoint-*` if present. Batch size, learning rate and save interval are the builder's choice within the 2-hour budget.
- [ ] **Step 4: Run the smoke test.** Expected: PASS.
- [ ] **Step 5: Commit** — `git add stage4_train.py tests/test_train_smoke.py && git commit -m "stage4: resumable cross-encoder training"`

---

### Task 4: Scoring systems

**Files:**
- Create: `stage4/systems.py`, `stage4/features.py`, `tests/test_systems.py`

**Interfaces:**
- Consumes: `guard_preview.guard_blocks(a, b) -> str | None`; `build_stage1.UNIT_MAP`, `ANT_MAP`.
- Produces:
  - `FLOOR = 0.70`
  - `cosine(a: list[str], b: list[str]) -> np.ndarray` (MiniLM, normalised, MPS; cached per text).
  - `features(a: str, b: str) -> np.ndarray` (`stage4/features.py`): `[number_mismatch, unit_mismatch, negation_mismatch, antonym_mismatch, name_order_mismatch]` as 0/1.
  - `WordFilter.fit(df_with_cos) -> WordFilter`, `.score(a, b, cos) -> np.ndarray` (logistic regression on `[cos] + features`).
  - `score_pairs(system: str, a, b, cos: np.ndarray, model_path: str | None = None) -> np.ndarray` for `system` in `{"cosine","guard","wordfilter","bge_reranker","quora_ce","verifier"}`: `-inf` where `cos < FLOOR`; `"cosine"` → cos; `"guard"` → cos, or `-inf` if `guard_blocks`; others → the model score (sigmoid for cross-encoders).
  - `CONTAMINATED = {"bge_reranker", "quora_ce"}`

- [ ] **Step 1: Write failing tests**

```python
def test_floor_rejects_all_systems():
    for s in ["cosine", "guard"]:
        assert np.isneginf(score_pairs(s, ["a"], ["b"], np.array([0.5]))).all()

def test_guard_rejects_number_change():
    assert np.isneginf(score_pairs("guard", ["top 10 films"], ["top 100 films"], np.array([.95])))[0]

def test_features_detect_slot_changes():
    assert features("Why is it hot?", "Why isn't it hot?")[2] == 1
    assert features("How do I learn Python?", "How can I learn Python?").sum() == 0

def test_verifier_scores_in_unit_interval(tiny_model_path):  # fixture: Task 3 smoke model
    s = score_pairs("verifier", ["q"], ["q"], np.array([.99]), tiny_model_path)
    assert 0 <= s[0] <= 1
```

- [ ] **Step 2: Add the `tiny_model_path` session fixture to `tests/conftest.py`** — runs `stage4_train.py --variant main --max-steps 4` with `STAGE4_TINY=200` into a temp dir and returns `<tmp>/main/final`.
- [ ] **Step 3: Run** `.venv/bin/pytest tests/test_systems.py -v`. Expected: FAIL.
- [ ] **Step 4: Implement `stage4/features.py` and `stage4/systems.py`.**
- [ ] **Step 5: Run tests.** Expected: PASS.
- [ ] **Step 6: Commit** — `git commit -m "stage4: unified scoring for all systems"`

---

### Task 5: Pair evaluation

**Files:**
- Create: `stage4_eval.py`, `tests/test_eval.py`

**Interfaces:**
- Consumes: Tasks 1, 2, 4. Trained models under `models/<variant>/final`.
- Produces: CLI `stage4_eval.py pairs --systems cosine,guard,wordfilter,bge_reranker,quora_ce,verifier:main,verifier:qqp,...`, writing:
  - `results/stage4_pairs.csv` — columns `system, test_set, budget, threshold, reuse, reuse_lo, reuse_hi, measured_wrong, served, flag_missed_budget, oracle_reuse, may_have_seen_test`.
  - `results/stage4_types.csv` — Stage 1 per-type pass rate at the 0.05 operating point, columns `system, type, pass_rate, seen_in_training` (`seen_in_training` False for `word_sense` always and for `role_swap`/`antonym` under `verifier:heldout`).
  - Thresholds are chosen on `threshold_dev.parquet` only. `flag_missed_budget` = measured_wrong > budget + 0.01. Unreachable → `reuse` NaN and `threshold` "not reachable".

- [ ] **Step 1: Write the failing test** — `test_eval_never_reads_test_for_thresholds`: monkeypatch `choose_threshold` to record the length of the arrays it receives; run the pair eval for `cosine` on tiny fixture data; assert every recorded length equals the length of the dev fixture, and that the output CSV contains all three budgets and the `oracle_reuse` column.
- [ ] **Step 2: Run it.** Expected: FAIL.
- [ ] **Step 3: Implement the `pairs` subcommand.**
- [ ] **Step 4: Run all tests.** Expected: PASS.
- [ ] **Step 5: Commit** — `git commit -m "stage4: pair-setting evaluation"`

---

### Task 6: Train main + QQP-only model, then checkpoint

**Files:** none new (runs Tasks 3 and 5).

- [ ] **Step 1: Train** `.venv/bin/python stage4_train.py --variant main` and then `--variant qqp`, each run in the background, resuming if interrupted. Expected: `models/main/final` and `models/qqp/final` exist.
- [ ] **Step 2: Evaluate** `.venv/bin/python stage4_eval.py pairs --systems cosine,guard,wordfilter,bge_reranker,quora_ce,verifier:main,verifier:qqp`.
- [ ] **Step 3: Checkpoint.** Compare `verifier:main` with `verifier:qqp` at budget 0.05 on `test_qqp`, `test_paws` and the held-out Stage 1 types. **If main's reuse on `test_qqp` is not higher than qqp's, stop and report to Ayush before Task 7.** Report how both compare to `quora_ce` either way, labelled as possibly contaminated.
- [ ] **Step 4: Commit results CSVs** — `git add results/stage4_pairs.csv results/stage4_types.csv && git commit -m "stage4: main vs QQP-only results"`

---

### Task 7: Live-cache simulation

**Files:**
- Create: `stage4/cache_eval.py`, `tests/test_cache_eval.py`; Modify: `stage4_eval.py` (add a `cache` subcommand)

**Interfaces:**
- Produces:
  - `duplicate_groups(pairs: pd.DataFrame) -> dict[str, int]` — normalised text → group id, from connected components of `label==1` pairs only.
  - `judge(query: str, retrieved: str, groups: dict, negatives: set[tuple[str,str]]) -> str` — `"correct"` if normalised texts are equal or share a group; `"wrong_labelled"` if the normalised pair (either order) is in `negatives`; else `"unknown"`.
  - `stage4_eval.py cache --systems ...` → `results/stage4_cache.csv` with `system, budget, served_rate, wrong_served_rate, unknown_share_of_wrong, exact_match_included` (rows for True and False).
- Cache = distinct normalised `a` questions of QQP validation; queries = each `b`; nearest stored by MiniLM cosine (excluding the query's own text only when `exact_match_included=False`); same dev thresholds as Task 5.

- [ ] **Step 1: Write failing tests**

```python
def test_transitive_duplicates_are_correct():
    p = pd.DataFrame({"a": ["A?", "B?"], "b": ["B?", "C?"], "label": [1, 1]})
    assert judge("a?", "c?", duplicate_groups(p), set()) == "correct"

def test_exact_match_is_correct_and_unknown_is_separate():
    g = duplicate_groups(pd.DataFrame({"a": ["X"], "b": ["Y"], "label": [0]}))
    assert judge("Same q", "same  Q", g, set()) == "correct"
    assert judge("X", "Y", g, {("x", "y")}) == "wrong_labelled"
    assert judge("X", "Z", g, {("x", "y")}) == "unknown"
```

- [ ] **Step 2: Run.** Expected: FAIL. **Step 3:** implement. **Step 4:** run all tests, expected PASS.
- [ ] **Step 5: Run** `.venv/bin/python stage4_eval.py cache --systems cosine,guard,wordfilter,bge_reranker,quora_ce,verifier:main`. Expected: `results/stage4_cache.csv` written.
- [ ] **Step 6: Commit** — `git commit -m "stage4: live-cache simulation"`

---

### Task 8: Latency

**Files:**
- Create: `stage4_latency.py`

**Interfaces:**
- Produces: `results/stage4_latency.csv` — `system, batch_size, mean_ms_per_candidate, p95_ms_per_candidate, mean_candidates_per_query` for `bge_reranker`, `quora_ce`, `verifier:main` at batch 1 and 32 on MPS, 20 warm-up calls, 500 timed candidates from `test_qqp`. `mean_candidates_per_query` from the cache simulation (candidates above the 0.70 floor).

- [ ] **Step 1: Implement and run** `.venv/bin/python stage4_latency.py`. Expected: 6 rows, all `mean_ms_per_candidate > 0`.
- [ ] **Step 2: Commit** — `git commit -m "stage4: latency on M5"`

---

### Task 9: Remaining ablations

- [ ] **Step 1: Train** `--variant qqp_paws` and `--variant heldout`.
- [ ] **Step 2: Re-run** `stage4_eval.py pairs` with all systems including `verifier:qqp_paws,verifier:heldout`. Expected: `stage4_types.csv` shows `seen_in_training=False` for role_swap/antonym under heldout.
- [ ] **Step 3: Commit** the updated CSVs.

---

### Task 10: Chart and README

**Files:**
- Create: `stage4_chart.py`; Modify: `README.md` (new "Stage 4 — a trained verifier" section, update headline bullets and Related work)

- [ ] **Step 1: Implement `stage4_chart.py`** → `results/stage4_chart.png`: horizontal bars of `reuse` at budget 0.05 on `test_qqp` per system with CI whiskers, contaminated systems hatched with a note, title stating the takeaway in plain words; and `results/stage4_types_chart.png` for per-type pass rates (seen vs unseen marked).
- [ ] **Step 2: Run it and open both PNGs.** Expected: readable at phone width (text ≥ 14pt at 1080 px wide).
- [ ] **Step 3: Write the README section**: setup, how to reproduce (`stage4_data.py`, `stage4_train.py`, `stage4_eval.py pairs|cache`, `stage4_latency.py`, `stage4_chart.py`), headline table, cache table, latency, per-type chart, and limitations (synthetic edits, seen vs unseen types, contaminated baselines, QQP label noise, unknown-pair counting).
- [ ] **Step 4: Run the full test suite** `.venv/bin/pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit** — `git add stage4_chart.py results/stage4_*.png README.md && git commit -m "stage4: charts and write-up"`. Do not push; Ayush decides when.
