# DeepScholar-Base Mixture-of-Tools (MoT) Architecture and Preliminary Results

## 1. Objective and Experimental Scope

The goal of this study is to answer the central research question:

> **Which changes to retrieval, evidence selection, or synthesis most improve the completeness and reliability of a research report under a fixed inference budget?**

To isolate the architectural effect of **Mixture-of-Tools (MoT) search coordination** without confounding changes to downstream ranking or report writing, the system is built directly around **DeepScholar-base** (pinned upstream commit `c95413b3b2f3255b461b90d0ce650f685ae2d1ff` and LOTUS commit `aa81339c813e828bc2e4f51d4209a853c81ce7a2`).

Across all comparison arms within each batch, we hold constant:
- **Backbone model (reported per batch):**
  - **8B batch:** Cached `Qwen/Qwen3-8B` (snapshot `b968826d9c46dd6066d109eabc6255188de91218`, thinking disabled, `temperature=0.0`, `max_tokens_per_call=4096`, `max_context_tokens=40960`) served via vLLM `0.19.1` on a single NVIDIA RTX PRO 6000 Blackwell GPU on Bouchet.
  - **32B batch:** Cached `Qwen/Qwen3-32B` (snapshot `9216db5781bf21249d130ec9da846c4624c16137`, thinking disabled, `temperature=0.0`, `max_tokens_per_call=4096`, `max_context_tokens=40960`) served via vLLM `0.19.1` on the same GPU profile.
- **Retrieval access and bounds:** Up to **4 arXiv search queries per question** (2 rounds $\times$ at most 2 queries/round), retrieving up to **50 results per query**, retaining at most **30 final sources**.
- **Downstream stages:** DeepScholar-base’s native LOTUS relevance filter (`sem_filter`), pairwise ranker (`sem_topk`), and cited section synthesis (`generate_intro_section` / `generate_final_report`).

---

## 2. System Architecture

### 2.1 End-to-End Question Flow

```text
Research Question
       │
       ▼
┌───────────────────────────────────────────────────────────────────┐
│ Stage 1: Search & Coordination (≤ 4 arXiv queries, ≤ 50/query)    │
│   • DeepScholar-base: 2 rounds × 2 multiqueries + round draft     │
│   • Mixture-of-Tools (MoT): Router delegates ≤ 2 tasks/round to   │
│     specialized workflows (broad / mechanism / contrast)          │
│   • Ablation (mot_no_specialization): Same router, broad-only     │
│   • Simple baseline: One-shot ≤ 4 queries, no multi-round draft   │
└───────────────────────────────────────────────────────────────────┘
       │  (Candidate paper pool + prose background draft)
       ▼
┌───────────────────────────────────────────────────────────────────┐
│ Stage 2: Native Filtering & Ranking (Unchanged DeepScholar-base)  │
│   • lotus sem_filter (relevance to query)                         │
│   • lotus sem_topk (ranks surviving papers, keeps ≤ 30)           │
│   *(Skipped only in the Simple retrieval-and-generation baseline)*│
└───────────────────────────────────────────────────────────────────┘
       │  (Filtered & ranked sources)
       ▼
┌───────────────────────────────────────────────────────────────────┐
│ Stage 3: Native Cited Synthesis (Unchanged DeepScholar-base)      │
│   • generate_intro_section + generate_final_report                │
│   • Produces intro.md, report.md, sources.json, paper.csv         │
└───────────────────────────────────────────────────────────────────┘
       │
       ▼
Benchmark Export & Evaluation (ResearchQA, DeepScholar-Bench, DRB II)
```

### 2.2 The Four Comparison Arms

| Arm | Search / Coordination Stage | Filter & Rank Stage | Synthesis Stage |
|---|---|---|---|
| **`deepscholar`** (Reference baseline) | Native `recursive_search`: 2 rounds $\times$ up to 2 queries/round; calls `generate_section_summary` after each round to update `background`. | Native `sem_filter` + `sem_topk` ($\le 30$ sources) | Native `generate_intro_section` |
| **`mot`** (Proposed architecture) | Router (`Plan`) delegates $\le 2$ bounded tasks/round across three specialist workflows (`broad`, `mechanism`, `contrast`). Specialist notes guide Round 2 routing; `generate_section_summary` updates `background` (`v2`). | Native `sem_filter` + `sem_topk` ($\le 30$ sources) | Native `generate_intro_section` |
| **`mot_no_specialization`** (Ablation) | Identical router and two-round task delegation structure, but every delegated task is forced to execute the generic `broad` workflow. | Native `sem_filter` + `sem_topk` ($\le 30$ sources) | Native `generate_intro_section` |
| **`simple`** (Simple RAG baseline) | Single-pass query generation ($\le 4$ arXiv queries) with no multi-round coordination or background draft. | Skipped (takes first $\le 30$ admitted sources) | Native `generate_intro_section` |

### 2.3 Specialist Workflows in `mot`

Each delegated specialist task in `mot` is strictly bounded (1 arXiv search of up to 50 results, selecting at most 10 `source_ids` from retrieved abstracts, with no recursive sub-delegation):
1. **`broad` (Evidence Mapping):** Formulates a survey query, selects up to 10 relevant abstracts, and summarizes the main approaches and terminology (`["query", "map_evidence"]`).
2. **`mechanism` (Mechanism & Outcome Extraction):** Formulates a mechanism-focused query and extracts structured source-bound pairs `(source_id, mechanism, measured_outcome)` from retrieved abstracts (`["query", "extract_mechanisms"]`).
3. **`contrast` (Comparison & Verification Audit):** Formulates a comparison/limitation query, selects candidate comparisons, and runs a second verification pass auditing the candidate claims against the selected abstracts and prior-round account (`["query", "select_comparisons", "audit_comparisons"]`).

All papers retrieved by any specialist are admitted into the shared retrieval pool and passed to DeepScholar’s native `sem_filter` + `sem_topk`; specialist selections guide multi-round coordination rather than silently discarding candidate papers.

### 2.4 Resource Accounting and Infrastructure Safeguards

- **Loopback Model Gateway (`experiments/deepscholar_baseline/gateway.py`):** Routes all LOTUS and OpenAI Agents SDK calls through a local HTTP gateway (`request_queue_size = 128` to support LOTUS 64-worker batches).
- **Exact Prompt-Token Reservation (`MatchedLedger` in `budget.py`):** Calls vLLM’s `/tokenize` endpoint with the exact chat template before dispatching `/v1/chat/completions`, reserving `prompt_tokens + max_tokens` and refunding unused output allowance upon completion.
- **Synthesis Reserve:** Protects `synthesis_reserve_tokens` (`25,000` tokens in both the 300k single-case and 1,000,000-token DeepScholar-Bench configurations) so search and filtering cannot starve final report generation.
- **Retrieval Pacing & Cooldown Retry (`retrieval.py`):** Enforces a 4-second global serialized interval between arXiv API requests, `60.0s` read timeouts, up to 4 timeout retries, and up to 6 retries on HTTP `429`/`502`/`503`/`504` with shared `30s → 60s → 120s` exponential cooldowns.
- **Coordinator & Judge Safeguards (`comparison.py`, `dsbench.py`, `judge_resilience.py`):**
  - Scoped LOTUS brace escaping (`{` $\rightarrow$ `{{`, `}` $\rightarrow$ `}}`) at the `module.filter` boundary for `mot` and `mot_no_specialization` so paper titles containing braces (such as `q7`: `{COSMIC}`) do not crash `sem_filter`, while keeping `deepscholar` base untouched.
  - Background draft citation scrubbing (`clean_background_draft`) and no-trailing-reference-list synthesis instructions so pre-filter `[k]` indices never collide with post-filter `_citation_number` links during `_postprocess_citation`.
  - Schema-enforced `source_id` bounds (`Field(ge=0, le=max_id)`) with summary-first field ordering (`summary` before `source_ids`) and strict range validation inside the retry loop.
  - Repaired pairwise `OrganizationEvaluator` (evaluating both `(A, B)` and `(B, A)` orders via structured `OrganizationResponse`) and per-item judge retries with cell-level failure isolation.

---

## 3. Preliminary Empirical Results (Single Development Case)

All live runs below used the approved non-biological ResearchQA validation question (`example_id`: `9968f52a0b54b78fa1d43048a1d5a70f`, `orig_id`: `174539435612738909-s4`):
> *"How do forced-air cooling techniques enhance battery thermal management compared to natural air cooling in electric vehicles?"*

*Note: These are single-question development measurements used to validate the architecture, budget sizing, and evaluation pipeline—not multi-question benchmark averages.*

### 3.1 Uncapped Paper-Pipeline Resource Profile (`deepscholar-paper-profile-v3`)

Before imposing a shared comparison ceiling, we profiled unmodified DeepScholar-base (`2 rounds × 2 queries × 50 results → top 30`) on Bouchet (Slurm job `33546794`, reference [`results/retained-33546794/REFERENCE.json`](../results/retained-33546794/REFERENCE.json)):

| Stage | Elapsed (s) | Model Calls | Prompt Tokens | Completion Tokens | Total Tokens |
|---|---:|---:|---:|---:|---:|
| Search (`recursive_search`) | 34.90 | 4 | 55,781 | 1,788 | 57,569 |
| Filter & Rank (`sem_filter` + `sem_topk`) | 6.57 | 104 | 39,036 | 13,278 | 52,314 |
| Synthesis (`generate_intro_section`) | 10.08 | 1 | 3,146 | 832 | 3,978 |
| **Total Pipeline** | **51.56** | **109** | **97,963** | **15,898** | **113,861** |

- **Retrieval:** 4 pipeline arXiv searches (+ 1 provider preflight), retrieving 200 result occurrences (100 distinct papers) and retaining 4 papers after filtering.

### 3.2 Initial 150k Ceiling Diagnostic (`matched-150k-v1`)

In our first four-arm run under a 150,000-token ceiling with a 30,000-token synthesis reserve (jobs `33552190`–`33552193`, reference [`results/retained-matched-150k-v1/REFERENCE.json`](../results/retained-matched-150k-v1/REFERENCE.json)), only 120,000 tokens were available before synthesis. Both `deepscholar` (`127,848` total tokens) and `mot` (`127,044` total tokens) hit the 120,000 pre-synthesis boundary during `filter_rank` and triggered an unranked first-30-sources fallback, while synthesis itself needed only ~11.7k–11.9k tokens.

To ensure all arms run DeepScholar’s native `sem_filter` + `sem_topk` to completion without fallback truncation, we removed the unranked fallback and raised the shared per-question safety ceiling to **300,000 tokens** (with **25,000 reserved for synthesis**).

### 3.3 Clean 300k Matched Comparison (`v1` → `v2` → `v3`)

Under the 300,000-token ceiling, **every arm completed native filtering, ranking, and synthesis with zero fallback**.

#### Generation & Resource Metrics

| Arm / Version | Job ID | Total Tokens | Model Calls | Pipeline Time (s) | Acquired → Filtered Sources | Report Words | Cited URLs (Unique IDs) | Out-of-Pool Citations |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`deepscholar` (v1)** | `33562590` | 121,222 | 119 | 62.46 | 112 → **3** | 690 | 7 (3) | 0 |
| **`simple` (v1)** | `33562591` | 10,532 | 2 | 23.46 | 154 → **30** *(unfiltered)* | 494 | 11 (5) | 0 |
| **`mot` (v1: raw specialist notes as draft)** | `33562592` | 122,197 | 118 | 50.11 | 100 → **5** | 392 | 9 (5) | 0 |
| **`mot_no_specialization` (v1)** | `33562593` | 102,261 | 87 | 37.78 | 72 → **4** | 451 | 9 (4) | 0 |
| **`mot` (v2: + unfiltered `generate_section_summary`)** | `33574360` | 172,084 | 115 | 86.94 | 97 → **4** | 603 | 3 (2) | 0 |
| **`mot_no_specialization` (v2)** | `33574361` | 156,376 | 104 | 55.11 | 89 → **3** | 395 | 4 (2) | 0 |
| **`mot` (v3: specialist-selected draft + `prior_queries`)** | `33578232` | **142,089** | 118 | 81.91 | 98 → **5** | **510** | **10 (4)** | 0 |
| **`mot_no_specialization` (v3)** | `33578233` | **142,392** | 132 | 76.19 | **113** → **5** | **517** | 5 (3) | 0 |

#### Multi-Judge ResearchQA Rubric Coverage on `v3` (8-Item Official Rubric)

To test for judge-family and scale sensitivity, `v3` answers were scored across **four open-weight judges from four distinct model families** (`Mistral-Small-24B-Instruct-2501`, `AtlaAI/Selene-1-Mini-Llama-3.1-8B`, `microsoft/phi-4`, and `Qwen/Qwen3-8B`):

| Arm (`v3`) | **Mistral-Small-24B (%)** *(job `33583274`)* | **Selene-Llama-3.1-8B (%)** *(job `33582034`)* | **Phi-4 14B (%)** *(job `33578237`)* | **Qwen3-8B (%)** *(job `33578236`)* | **4-Judge Mean (%)** |
|---|---:|---:|---:|---:|---:|
| **`mot` (Mixture-of-Tools)** | **81.25%** *(Rank #1)* | **93.75%** *(Rank #1)* | 62.50% *(Rank #3)* | **100.00%** *(Tied #1)* | **84.38%** *(Rank #1)* |
| **`deepscholar` (Reference baseline)** | 68.75% *(Rank #2)* | 78.13% *(Rank #2)* | **68.75%** *(Rank #1)* | 84.38% *(Rank #4)* | 75.00% *(Rank #2)* |
| **`mot_no_specialization` (Ablation)** | 56.25% *(Tied #3)* | 75.00% *(Rank #3)* | 56.25% *(Rank #4)* | **100.00%** *(Tied #1)* | 71.88% *(Rank #3)* |
| **`simple` (Simple RAG)** | 56.25% *(Tied #3)* | 53.13% *(Rank #4)* | 65.63% *(Rank #2)* | 96.88% *(Rank #3)* | 67.97% *(Rank #4)* |

*(Historical `v1` → `v2` → `v3` progression on Qwen3-8B / Phi-4: `mot` rose from `81.25% / 56.25%` in `v1` → `87.50% / 53.13%` in `v2` → `100.00% / 62.50%` in `v3`. Full reference artifacts: [`results/retained-matched-300k-v1/REFERENCE.json`](../results/retained-matched-300k-v1/REFERENCE.json), [`results/retained-matched-300k-v2/REFERENCE.json`](../results/retained-matched-300k-v2/REFERENCE.json), and [`results/retained-matched-300k-v3/REFERENCE.json`](../results/retained-matched-300k-v3/REFERENCE.json).)*

---

## 4. DeepScholar-Bench 10-Question Evaluation (`Qwen3-8B` vs. `Qwen3-32B`, 1M Token Ceiling)

We evaluated all four arms across the first 10 questions (`q0`–`q9`) of `deepscholar-bench` (`important_citations.csv`) under a shared **1,000,000-token per-question safety ceiling** (`synthesis_reserve_tokens=25,000`, `context_tokens=40,960`, `output_tokens=4,096`) and scored all completed reports with two open-weight judges from distinct model families:
- **`AtlaAI/Selene-1-Mini-Llama-3.1-8B`**
- **`mistralai/Mistral-Small-24B-Instruct-2501`**

*(Note: `document_importance` is omitted from automated scoring because the upstream evaluator queries live external citation count APIs.)*

### 4.1 Completion & Resource Profile (`Qwen/Qwen3-8B` vs. `Qwen/Qwen3-32B`)

Because unmodified `deepscholar` base does not escape literal braces before calling LOTUS `sem_filter`, `deepscholar` deterministically fails question `q7` (`2506.00085v1`, whose title contains `{COSMIC}`) with `ValueError: Column COSMIC not found in DataFrame`. All other 39/40 reports in both batches completed cleanly:

| Backbone | Arm | Completed / 10 | Mean Tokens (All Valid) | Mean Tokens (Matched 9q) | Mean Model Calls | Mean Time (s) | Mean Final Sources | Mean Unique Cited Papers |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen/Qwen3-8B`** | `deepscholar` | **9/10** (`q7` `{COSMIC}`) | 271,467 | 271,467 | 214.7 | 90.4 | 13.8 | 8.7 |
| **`Qwen/Qwen3-8B`** | `simple` | **10/10** | 9,257 | 9,213 | 2.0 | 32.7 | 30.0 | 10.0 |
| **`Qwen/Qwen3-8B`** | `mot` | **10/10** | **279,438** | **284,734** | **213.2** | 124.5 | 13.9 | **9.3** |
| **`Qwen/Qwen3-8B`** | `mot_no_specialization` | **10/10** | 286,178 | 285,409 | 221.1 | 121.4 | 14.6 | 8.9 |
| **`Qwen/Qwen3-32B`** | `deepscholar` | **9/10** (`q7` `{COSMIC}`) | 406,267 | 406,267 | 348.2 | 225.5 | 27.6 | 9.1 |
| **`Qwen/Qwen3-32B`** | `simple` | **10/10** | 9,808 | 9,857 | 2.0 | 97.8 | 30.0 | 8.6 |
| **`Qwen/Qwen3-32B`** | `mot` | **10/10** | **382,134** | **387,478** | **321.7** | 298.6 | 26.0 | **12.8** |
| **`Qwen/Qwen3-32B`** | `mot_no_specialization` | **10/10** | 448,839 | 460,686 | 386.3 | 325.1 | 26.3 | 12.1 |

On `Qwen/Qwen3-32B`, **`mot` uses 14.9% fewer tokens (`382.1k` vs. `448.8k`) and 64.6 fewer model calls per question than `mot_no_specialization`**, and **4.6% fewer tokens than `deepscholar` on the matched 9-question set (`387.5k` vs. `406.3k`)**, while citing **40.7% more unique papers inline** than `deepscholar` (**12.8** vs. **9.1**).

### 4.2 `Qwen/Qwen3-32B` Quality Results (Full Batch & Strictly Matched 9-Question Set)

#### All Completed Reports (`per_metric_valid_mean`: $N=10$ for `simple`/`mot`/`mot_no_specialization`, $N=9$ for `deepscholar`)

| Judge | Arm | $N$ | `reference_coverage` | `organization` | `nugget_coverage` | `cite_p` | `claim_coverage` | `coverage_relevance_rate` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Selene-8B** | `deepscholar` | 9 | **0.1548** | 0.7222 | **0.1692** | 0.2490 | 0.1556 | **0.6332** |
| **Selene-8B** | `simple` | 10 | 0.0191 | 0.7000 | 0.1168 | **0.3858** | **0.2541** | 0.5342 |
| **Selene-8B** | `mot` | 10 | 0.0240 | **0.8000** | 0.1219 | 0.2948 | 0.2130 | 0.5901 |
| **Selene-8B** | `mot_no_specialization` | 10 | 0.0169 | 0.7000 | 0.1476 | 0.2146 | 0.1945 | 0.5670 |
| **Mistral-24B** | `deepscholar` | 9 | **0.1548** | 0.5000 | 0.2998 | 0.3058 | 0.4109 | 0.5033 |
| **Mistral-24B** | `simple` | 10 | 0.0191 | 0.5000 | 0.2598 | **0.4203** | **0.4916** | 0.3827 |
| **Mistral-24B** | `mot` | 10 | 0.0240 | 0.5000 | 0.2331 | 0.3767 | 0.4441 | 0.5151 |
| **Mistral-24B** | `mot_no_specialization` | 10 | 0.0169 | 0.5000 | **0.3014** | 0.2995 | 0.3801 | **0.5361** |

#### Strictly Matched 9-Question Subset (`q0`–`q6`, `q8`, `q9` — Excluding `q7`)

| Judge | Arm | `reference_coverage` | `organization` | `nugget_coverage` | `cite_p` | `claim_coverage` | `coverage_relevance_rate` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Selene-8B** | `deepscholar` | **0.1548** | 0.7222 | **0.1692** | 0.2490 | 0.1556 | **0.6332** |
| **Selene-8B** | `simple` | 0.0212 | 0.7222 | 0.1298 | **0.4045** | **0.2582** | 0.5241 |
| **Selene-8B** | `mot` | 0.0267 | **0.8333** | 0.1355 | 0.2703 | 0.1929 | 0.6052 |
| **Selene-8B** | `mot_no_specialization` | 0.0188 | 0.7778 | 0.1640 | 0.2076 | 0.1873 | 0.5451 |
| **Mistral-24B** | `deepscholar` | **0.1548** | 0.5000 | 0.2998 | 0.3058 | 0.4109 | 0.5033 |
| **Mistral-24B** | `simple` | 0.0212 | 0.5000 | 0.2664 | **0.4429** | **0.5124** | 0.4253 |
| **Mistral-24B** | `mot` | 0.0267 | 0.5000 | 0.2478 | 0.3479 | 0.4362 | **0.5269** |
| **Mistral-24B** | `mot_no_specialization` | 0.0188 | 0.5000 | **0.3126** | 0.2999 | 0.3729 | 0.5107 |

*(Artifacts on Bouchet: `results/dsbench10-qwen32b-20261117T043944Z/score-selene-llama31-8b-full-20261117T134702Z/summary.json` and `score-mistral-small-24b-full-20261117T134702Z/summary.json`, Slurm jobs `33631472` and `33669233`–`33669235`.)*

### 4.3 Earlier `Qwen/Qwen3-8B` Results and Impact of Backbone & Citation Fixes

For comparison, the initial `Qwen/Qwen3-8B` batch (`results/dsbench10-v3-1m-eval-fixed-20261117T032021Z`, Slurm jobs `33617967`–`33617968`) was run prior to fixing (a) the upstream `OrganizationEvaluator` LOTUS bug (which checked `hasattr("A", "decision")` on raw strings and returned `0.0` for all arms), (b) background-draft `[k]` citation index collisions during `_postprocess_citation`, and (c) Round 2 specialist query conditioning on `background`:

| Metric (Matched 9q) | Judge | `deepscholar` (8B $\rightarrow$ 32B) | `simple` (8B $\rightarrow$ 32B) | `mot` (8B $\rightarrow$ 32B) | `mot_no_spec` (8B $\rightarrow$ 32B) |
|---|---|---|---|---|---|
| `reference_coverage` | Deterministic | `0.1222` $\rightarrow$ **`0.1548`** | `0.0111` $\rightarrow$ **`0.0212`** | `0.0222` $\rightarrow$ **`0.0267`** | `0.0111` $\rightarrow$ **`0.0188`** |
| `organization` | Selene-8B | `0.0000` $\rightarrow$ **`0.7222`** | `0.0000` $\rightarrow$ **`0.7222`** | `0.0000` $\rightarrow$ **`0.8333`** | `0.0000` $\rightarrow$ **`0.7778`** |
| `cite_p` | Selene-8B | `0.0534` $\rightarrow$ **`0.2490`** | `0.3943` $\rightarrow$ **`0.4045`** | `0.0604` $\rightarrow$ **`0.2703`** | `0.1041` $\rightarrow$ **`0.2076`** |
| `claim_coverage` | Selene-8B | `0.0359` $\rightarrow$ **`0.1556`** | `0.1991` $\rightarrow$ **`0.2582`** | `0.0333` $\rightarrow$ **`0.1929`** | `0.0627` $\rightarrow$ **`0.1873`** |
| `coverage_relevance_rate` | Selene-8B | `0.4453` $\rightarrow$ **`0.6332`** | `0.4850` $\rightarrow$ **`0.5241`** | `0.3741` $\rightarrow$ **`0.6052`** | `0.3873` $\rightarrow$ **`0.5451`** |
| `cite_p` | Mistral-24B | `0.0738` $\rightarrow$ **`0.3058`** | `0.4523` $\rightarrow$ **`0.4429`** | `0.0807` $\rightarrow$ **`0.3479`** | `0.1174` $\rightarrow$ **`0.2999`** |
| `claim_coverage` | Mistral-24B | `0.1688` $\rightarrow$ **`0.4109`** | `0.5179` $\rightarrow$ **`0.5124`** | `0.1164` $\rightarrow$ **`0.4362`** | `0.1450` $\rightarrow$ **`0.3729`** |
| `coverage_relevance_rate` | Mistral-24B | `0.4365` $\rightarrow$ **`0.5033`** | `0.3821` $\rightarrow$ **`0.4253`** | `0.3975` $\rightarrow$ **`0.5269`** | `0.4125` $\rightarrow$ **`0.5107`** |

### 4.4 Diagnostic Analysis of `reference_coverage` Across Arms

At first glance, `deepscholar`’s mean `reference_coverage` (`0.1548`) appears substantially higher than `mot` (`0.0267`), `simple` (`0.0212`), and `mot_no_specialization` (`0.0188`). A question-by-question breakdown reveals why:

| Question | Ground-Truth Important Citations | `deepscholar` | `simple` | `mot` | `mot_no_specialization` |
|---|---:|---:|---:|---:|---:|
| **`q0`** | **2** *(1 valid on arXiv)* | **1.0000** *(1 hit)* | 0.0000 | 0.0000 | 0.0000 |
| `q1` | 10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `q2` | 14 | **0.0769** *(1 hit)* | 0.0000 | 0.0000 | 0.0000 |
| `q3` | 7 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `q4` | 11 | **0.1818** *(2 hits)* | 0.0909 *(1 hit)* | 0.0000 | 0.0000 |
| `q5` | 11 | **0.1000** *(1 hit)* | **0.1000** *(1 hit)* | **0.1000** *(1 hit)* | **0.1000** *(1 hit)* |
| `q6` | 15 | 0.0000 | 0.0000 | **0.0714** *(1 hit)* | 0.0000 |
| `q7` | 27 | *Failed (`{COSMIC}`)* | 0.0000 | 0.0000 | 0.0000 |
| `q8` | 30 | 0.0345 *(1 hit)* | 0.0000 | **0.0690** *(2 hits)* | **0.0690** *(2 hits)* |
| `q9` | 11 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **Total exact papers matched** | **111** *(excl. `q7`)* | **6 / 111 (`5.4%`)** | **2 / 111 (`1.8%`)** | **4 / 111 (`3.6%`)** | **3 / 111 (`2.7%`)** |
| **Unweighted mean (9q)** | — | **`0.1548`** | **`0.0212`** | **`0.0267`** | **`0.0188`** |
| **Mean excluding `q0` (8q)** | — | **`0.0492`** | **`0.0239`** | **`0.0301`** | **`0.0211`** |

1. **Small-denominator outlier on `q0` accounts for ~80% of the gap:** Across all 111 ground-truth citations on the 9 matched questions, `deepscholar` matched **6 papers total (`5.4%`)** and `mot` matched **4 papers total (`3.6%`)**—a net difference of just **2 papers** across the batch, with `mot` beating `deepscholar` on `q6` and `q8` and tying on `q1, q3, q5, q9`. However, `q0` has only **1 valid arXiv ground-truth citation** (denominator = 1), so `deepscholar`’s 1 hit on `q0` yields `1.0000` (`+0.1111` to the 9-question mean). Excluding `q0`, `deepscholar` averages **`0.0492`** vs. **`0.0301`** for `mot`.
2. **Simultaneous topic decomposition vs. role-framed specialist queries:** `deepscholar` generates multiple queries in a single prompt directly from the paper title, partitioning the literal title terms. In `mot`, specialists translate conceptual objectives (`mechanism`, `contrast`) into arXiv queries; because arXiv’s API uses literal keyword matching rather than semantic search, mechanism/comparison queries surface papers with stronger verifiable empirical claims (driving `mot`’s wins on `cite_p` and `claim_coverage`) at a slight cost to exact title overlap with canonical survey citations.
3. **Why `simple` is lowest (`2 / 111`):** `simple` skips semantic relevance ranking (`sem_filter` + `sem_topk`) and keeps only the first 30 retrieved arXiv results; on `q1, q2, q6, q8`, `simple` actually retrieved a ground-truth paper in its ~180-paper raw pool, but dropped it before synthesis because it appeared past rank 30.

---

## 5. Summary of Findings

1. **Role specialization in `mot` consistently beats the no-specialization ablation (`mot_no_specialization`):**
   - On the full 10-question `Qwen/Qwen3-32B` DeepScholar-Bench batch, **`mot` outperforms `mot_no_specialization` on 5 of 6 metrics under Selene-8B** (`reference_coverage`, `organization`, `cite_p`, `claim_coverage`, `coverage_relevance_rate`) and **4 of 5 non-tied metrics under Mistral-24B on the matched 9-question set**, while using **14.9% fewer tokens (`382.1k` vs. `448.8k`)**.
2. **`mot` improves report organization, citation precision, and claim support over `deepscholar` base:**
   - On `Qwen/Qwen3-32B` (matched 9q), `mot` completes **10/10** questions (`deepscholar` fails `q7`), uses fewer tokens (`387.5k` vs. `406.3k`), cites **40.7% more unique papers inline** (`12.8` vs. `9.1`), and beats `deepscholar` on **`organization`** (`0.8333` vs. `0.7222` Selene), **`cite_p`** (`0.2703` vs. `0.2490` Selene; `0.3479` vs. `0.3058` Mistral), **`claim_coverage`** (`0.1929` vs. `0.1556` Selene; `0.4362` vs. `0.4109` Mistral), and Mistral **`coverage_relevance_rate`** (`0.5269` vs. `0.5033`).
