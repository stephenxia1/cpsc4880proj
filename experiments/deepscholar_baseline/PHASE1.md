# DeepScholar-base baseline integration — historical phase 1 snapshot

**Phase 1: native I/O and offline integration. Not live-ready.**

This is a new isolated checkout at
`/Users/etherite/Downloads/cpsc4880proj-deepscholar-baseline`, cloned from
`79c823416e45e453112c65921d3c51140a345756`. Uncommitted changes from the
original checkout were deliberately not copied. No old experimental
orchestration, citation repair, prompts, or stopping modifications are used.

## What runs

`integration.py` provides:

- Exact upstream commit and clean-source verification, with source hashes.
- A task-only request schema: unknown fields (including gold answers/rubrics)
  are rejected. No dataset is opened automatically.
- Explicit single-backbone configuration for all four upstream LM roles.
  Independent stage objects retain distinct accounting; no hosted model default
  is silently used. Credentials are supplied separately.
- A native pipeline-call adapter that preserves `report.md`, `intro.md`,
  `paper.csv`, source records, stats, and errors in an exclusive run directory.
  Upstream can swallow an exception into `stats["error"]`; this adapter marks
  that as a failed run, not a successful empty answer.
- An offline CLI with **no live switch**, dataset selection, judging, or
  automatic retries/resumption.

The candidate YAML uses cached Qwen3-8B, not DR-Tulu, for every role. This is a
configuration candidate, not an approved/frozen backbone or evaluation budget.
The recursive profile is for integration work; it is **not** a decision to
replace the intended agentic comparator with an easier baseline.

## Commands

Run from this checkout with Python 3.10+ and pandas, PyYAML, pytest installed:

```bash
python -m experiments.deepscholar_baseline.cli preflight
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest \
  -c experiments/deepscholar_baseline/pytest.ini \
  experiments/deepscholar_baseline/tests
python -m experiments.deepscholar_baseline.cli offline-smoke \
  --output results/deepscholar-baseline/offline-io-001
```

The smoke uses an opaque fixture and a scripted callable. **It is not an
upstream end-to-end model run.** Tests execute the actual upstream pipeline
orchestrator with scripted stage boundaries, plus selected actual upstream
functions extracted via AST to avoid importing unavailable SDK dependencies.
All test socket connections are denied. No test contacts a model, retriever,
tokenizer host, or judge.

The test suite is outside the historical `tests/` directory so it does not
inherit that directory's DR-Tulu imports or fake-agent fixtures.

## Pinned upstream

Repository: `https://github.com/guestrin-lab/deepscholar-bench`

Commit: `c95413b3b2f3255b461b90d0ce650f685ae2d1ff`

Only the source tree needed for integration was checked out using sparse
checkout. Dataset, exemplar, rubric, and trace contents were not opened.
Upstream source files remain unmodified.

For a fresh source-only checkout:

```bash
git clone --filter=blob:none --no-checkout --depth 1 \
  https://github.com/guestrin-lab/deepscholar-bench.git \
  third_party/deepscholar-bench
git -C third_party/deepscholar-bench fetch --depth 1 origin \
  c95413b3b2f3255b461b90d0ce650f685ae2d1ff
git -C third_party/deepscholar-bench sparse-checkout set deepscholar_base
git -C third_party/deepscholar-bench checkout --detach \
  c95413b3b2f3255b461b90d0ce650f685ae2d1ff
```

## Confirmed upstream issues

Four strict expected-failure tests preserve these observations:

1. **Agentic source accumulation:** `AgentContext.merge_papers_df()` retains
   only incoming rows whose URLs are already in the pool. New discoveries after
   the initial batch are dropped.
2. **Read updates:** the same method concatenates old rows before updates and
   uses `drop_duplicates()` with its default keep-first behavior. Updated
   source text is not retained.
3. **Recursive accumulation:** each round assigns its results/queries over the
   previous round. Summaries provide background, but the final document pool
   does not include all rounds.
4. **Agentic output allowance:** `_lotus_lm_to_openai_lm()` constructs SDK
   `ModelSettings` without forwarding the configured output-token allowance.

Additional code-inspection concerns, not runtime-validated yet:

- The agentic SDK client takes an API base but does not forward the supplied
  per-LM API key. It can instead pick up an environment key.
- LOTUS's provider-qualified model ID is sent unchanged to the direct OpenAI
  SDK, which may not match a local server's served-model-name.
- The agentic search has a hardcoded 100-turn limit, not a shared inference
  budget. Its output limit does not cover the entire pipeline.
- `Configs.initialize_lms()` mutates its default LM kwargs while constructing
  stage models. The adapter explicitly constructs every stage rather than
  relying on those derived defaults; actual dependency validation is pending.

Do not silently fix these while calling the result an unmodified reproduction.
Preserve the raw pin and make any necessary bugfix overlay separately
identifiable and testable. The matched proposed system must inherit the same
baseline fixes.

## Before the first live baseline

1. Install and lock a **separate** upstream runtime environment. Upstream
   requirements reference LOTUS's moving Git HEAD, so the DeepScholar commit
   alone does not make the environment reproducible. Do not modify the shared
   experiment environments.
2. Resolve the confirmed accumulation/SDK issues in a documented overlay,
   retaining the unmodified source and negative tests.
3. Enforce the benchmark's blocked-source, corpus, and date restrictions on
   **every** upstream retrieval/read path, including redirects and retries.
   The current request stores restrictions; passing an `end_date` is NOT a
   substitute for a policy guard.
4. Enforce a total per-query inference/retrieval budget across LOTUS calls,
   the Agents SDK, hidden retries, filtering, category work and synthesis.
   Per-call maxima and source counts are NOT a total inference budget.
5. Validate benchmark-specific native citation/export adapters. Do not feed
   DeepScholar Markdown through the existing DR-Tulu `<cite>` exporters.
   Evaluate the native narrative separately from the appended reference tables
   under a declared output-length policy.
6. Select one existing, explicitly approved non-biological development task;
   coordinate provider/GPU access and run one bounded readiness check. Do not
   automatically reuse held-out or stopping-comparison questions.

No full benchmark run, model download, cluster deployment, or quality claim
is part of this phase.
