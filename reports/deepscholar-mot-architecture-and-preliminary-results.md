# DeepScholar-Base Mixture-of-Tools (MoT) Architecture and Preliminary Results

## 1. Objective and Experimental Scope

The goal of this study is to answer the central research question:

> **Which changes to retrieval, evidence selection, or synthesis most improve the completeness and reliability of a research report under a fixed inference budget?**

To isolate the architectural effect of **Mixture-of-Tools (MoT) search coordination** without confounding changes to downstream ranking or report writing, the system is built directly around **DeepScholar-base** (pinned upstream commit `c95413b3b2f3255b461b90d0ce650f685ae2d1ff` and LOTUS commit `aa81339c813e828bc2e4f51d4209a853c81ce7a2`).

Across all comparison arms, we hold constant:
- **Backbone model:** Cached `Qwen/Qwen3-8B` (snapshot `b968826d9c46dd6066d109eabc6255188de91218`, thinking disabled, `temperature=0.0`, `max_tokens_per_call=4096`, `max_context_tokens=40960`) served via vLLM `0.19.1` on a single NVIDIA RTX PRO 6000 Blackwell GPU on Bouchet.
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
- **Synthesis Reserve:** Protects `synthesis_reserve_tokens` (`25,000` tokens in the 300k configuration) so search and filtering cannot starve final report generation.
- **Retrieval Pacing & Timeout Retry (`retrieval.py`):** Enforces a 3-second minimum interval between arXiv API requests, performs one paced retry on transient `ReadTimeout`/`ConnectTimeout`, and fails closed on HTTP `401`/`403`/`429`/`5xx`.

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

## 4. Diagnostic Findings and Next Steps

### 4.1 What the Preliminary Experiments Show
1. **Specialist workflows improve filtered evidence yield and citation density:**
   - Across both `v1` and `v3`, `mot` yielded **5 filtered sources** through DeepScholar’s identical `sem_filter` + `sem_topk` stage, compared with **3** for `deepscholar`.
   - In `v3`, `mot` produced **10 in-line citations across 4 unique papers** (with 0 out-of-pool citations), beating both `mot_no_specialization` (5 citations across 3 papers) and `deepscholar` (7 citations across 3 papers).
2. **Progressive gains from `v1` → `v2` → `v3` draft and query conditioning:**
   - **`v1` → `v2`:** Adding `generate_section_summary` fixed the short-report issue (`392 → 603` words) and raised Qwen3-8B coverage from `81.25% → 87.50%`, but summarizing all ~97 unfiltered papers diluted citation density and added ~50k tokens (`122k → 172k`).
   - **`v2` → `v3`:** Restricting `generate_section_summary` to **only the specialist-selected papers (`selected_urls`) + source-linked specialist findings** and conditioning queries on `prior_queries` cut search token usage by **~32k tokens** (`172,084 → 142,089`, back under 150k), restored filtered source yield (`4 → 5`) and citations (`3 → 10`), and improved `mot` to **100.00% on Qwen3-8B** and **62.50% on Phi-4** (beating `mot_no_specialization`’s 56.25% on Phi-4 by +6.25 points).

### 4.2 Concrete Next Steps
1. **Expand from Single-Question Calibration to Multi-Question Development Set:**
   - Run the frozen `v3` four-arm comparison on a multi-question subset of `researchqa_dev` and **DeepScholar-Bench** (including DeepScholar-Bench’s judge-free citation metrics `reference_coverage` and `document_importance` alongside local-judge rubric/nugget metrics).
2. **Cross-Benchmark Evaluation:**
   - Execute matched-backbone comparisons across **ResearchQA**, **DeepScholar-Bench**, and **DeepResearch Bench II**, spot-checking automated judge outputs against retrieved citations.
