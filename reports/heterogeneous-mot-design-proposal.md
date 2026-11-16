# Heterogeneous Mixture-of-Tools (MoT) Design Proposal: Breadth, Citation-Graph Recall, and Full-Text Depth

## 1. Motivation: From Prompt Routing (`v1`–`v3`) to True Tool Routing

Our `v1` $\to$ `v2` $\to$ `v3` progression ([`deepscholar-mot-architecture-and-preliminary-results.md`](./deepscholar-mot-architecture-and-preliminary-results.md)) established a tightly controlled baseline on `DeepScholar-base` under the 300,000-token `MatchedLedger` harness:
- In `matched-300k-v3`, restricting round drafts to specialist-selected papers (`selected_urls`) and conditioning queries on `prior_queries` cut search overhead by ~30k tokens (`172,084` $\to$ `142,089` total tokens), reached **100.00% rubric coverage on Qwen3-8B** (`8/8 Completely`), and outperformed the unspecialized ablation (`mot_no_specialization`) on the stricter `microsoft/phi-4` judge (**62.50% vs. 56.25%**, with **10 in-line citations across 4 unique sources** vs. 5 across 3).

However, two structural limitations remain in `v3`:
1. **Prompt specialization vs. tool heterogeneity:** In `v1`–`v3`, the `broad`, `mechanism`, and `contrast` workflows all invoke the **same underlying tool**—keyword search over 150-word arXiv abstracts (`retrieval.search("ARXIV", query, 50)`). This is *prompt routing*, not a true *Mixture of Tools*.
2. **The abstract-only information ceiling:** Even on the `v3` development case, `deepscholar` slightly edges `mot` on the Phi-4 judge (`68.75%` vs. `62.50%`) while both leave ~158,000 tokens of the 300,000-token budget unused. Relying exclusively on keyword search over abstracts creates two hard blind spots across our target benchmarks:
   - **Lexical recall gap (hurts DeepScholar-Bench):** Seminal or follow-up papers that use different terminology than the router's keyword query are never retrieved, depressing `reference_coverage` and `document_importance`.
   - **Abstract compression gap (hurts ResearchQA & DeepResearch Bench II):** Abstracts summarize high-level claims (*"improves thermal uniformity by 18%"*) while omitting the physical mechanism, boundary conditions, baseline setup, and failure modes tested by fine-grained expert rubrics.
3. **Downstream filter erasure:** In `v1`–`v3`, all retrieved papers pass through unmodified LOTUS `sem_filter` + `sem_topk` on abstract snippets alone, which can discard papers selected by `mechanism` or `contrast` specialists and strips structured specialist findings before final synthesis (`generate_intro_section`).

---

## 2. Proposed Architecture: Heterogeneous Mixture-of-Tools (`MoT-Het`)

We upgrade Stage 1 from multi-prompt keyword search to a **heterogeneous three-tool coordinator** that trades off **Breadth** (lexical discovery), **Recall** (citation-graph traversal), and **Depth** (selective full-text reading) under the shared `MatchedLedger` budget, and preserves verified evidence into Stage 2/3.

### 2.1 End-to-End Pipeline Diagram

```text
Research Question
       │
       ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Stage 1: Heterogeneous MoT Coordinator (2 Rounds, Shared Budget Ledger) │
│                                                                         │
│  Round 1 — Breadth Discovery:                                           │
│    • Dispatches ≤ 2 `arxiv_search` calls (titles + abstracts)           │
│    • Identifies high-signal seed papers & builds Round 1 draft          │
│                                                                         │
│  Round 2 — Adaptive Tool Routing (Router selects ≤ 2 tool actions):     │
│    ├─ Tool A: `arxiv_search(query)`        [Lexical Breadth]            │
│    │    Covers missing sub-topics via keyword query                     │
│    ├─ Tool B: `citation_hop(seed_url)`     [Graph Recall]               │
│    │    Expands backward references & forward citations of top seeds    │
│    └─ Tool C: `read_fulltext(seed_url)`    [Empirical Depth]            │
│         Fetches arXiv HTML/PDF body sections (Methods/Results/Limits)   │
│         and extracts source-bound (mechanism, metric, limitation) notes │
└─────────────────────────────────────────────────────────────────────────┘
       │  (Candidate pool + enriched snippets + pinned specialist URLs)
       ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Stage 2: Evidence-Pinned Filtering & Ranking                            │
│    • Native LOTUS `sem_filter` + `sem_topk` over candidate pool         │
│    • Enriched snippets from `read_fulltext` remain attached to papers   │
│    • Verified `read_fulltext` / `contrast` sources are pinned (≤ 5)     │
│      within the ≤ 30 final source cap                                   │
└─────────────────────────────────────────────────────────────────────────┘
       │  (≤ 30 ranked sources + structured evidence-backed background)
       ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Stage 3: Cited Report Synthesis                                         │
│    • Native `generate_intro_section` + `generate_final_report`          │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Tool Specifications and Cost-Information Profiles

Each tool has a distinct cost profile, failure boundary, and information yield, turning the router into a genuine **budget-constrained scheduler**:

| Tool | Input Schema | External Provider | Typical Token Cost | Primary Information Gain |
|---|---|---|---:|---|
| **`arxiv_search`** | `query: str` (1–10 keywords, no boolean syntax) | arXiv Atom API (`export.arxiv.org`) | ~3k–5k tokens (selection pass over $\le 50$ abstracts) | **Breadth:** Fast lexical survey of terminology and candidate papers. |
| **`citation_hop`** | `seed_url: str`, `direction: "both" \| "references" \| "citations"` | OpenAlex / Semantic Scholar Graph API (keyed by arXiv ID, pre-cutoff filtered) | ~3k–5k tokens (selection pass over $\le 30$ neighbor abstracts) | **Recall:** Discovers foundational papers and direct follow-ups missed by keyword queries. |
| **`read_fulltext`** | `seed_url: str`, `focus_questions: list[str]` | arXiv HTML (`arxiv.org/html/<id>` / `ar5iv`) with PDF text fallback | ~8k–14k tokens (section chunk extraction + structured audit) | **Depth:** Extracts quantitative baselines, operating conditions, mechanisms, and failure modes absent from abstracts. |

### 3.1 Tool A: `arxiv_search` (Lexical Breadth)
- Identical to the existing policy-enforcing adapter in `experiments/deepscholar_baseline/retrieval.py` (3-second pacing, temporal `end_date` filtering, up to 50 results per call).
- Used in Round 1 to establish the initial candidate pool and optionally in Round 2 if an entire sub-aspect of the question has zero coverage.

### 3.2 Tool B: `citation_hop` (Citation-Graph Recall)
- **Problem solved:** In scientific literature synthesis (DeepScholar-Bench), ground-truth related-work sections consistently cite canonical foundational papers that may not share exact surface keywords with the user's prompt.
- **Execution:**
  1. Given a `seed_url` selected in Round 1 (e.g., `http://arxiv.org/abs/2305.12345`), extracts the normalized arXiv ID.
  2. Queries OpenAlex (`works/https://doi.org/10.48550/arXiv.<id>`) or Semantic Scholar (`paper/ARXIV:<id>?fields=references.externalIds,references.title,references.abstract,references.publicationDate,citations...`) under the same 3-second paced HTTP adapter and temporal `end_date` guard.
  3. Admits up to 30 neighbor papers with valid arXiv IDs and abstracts published before `end_date` into `retrieval.sources`, and selects up to 10 `source_ids` that fill missing methodological lineage.

### 3.3 Tool C: `read_fulltext` (Section-Level Empirical Depth)
- **Problem solved:** ResearchQA and DeepResearch Bench II rubrics penalize vague qualitative claims and reward specific physical/algorithmic mechanisms, quantitative comparisons, and explicit limitations.
- **Execution:**
  1. Given 1–2 top-ranked `seed_url` papers already in `retrieval.sources` whose abstracts lack concrete numbers or mechanism details, fetches the paper's structured HTML (`arXiv HTML` / `ar5iv`, falling back to bounded PDF text extraction if HTML is unavailable).
  2. Strips boilerplate/bibliography and selects the high-signal body sections (`Methodology`, `Experimental Results / Discussion`, `Limitations / Conclusion`), capped at a strict token budget (`<= 6,000` input tokens per paper).
  3. Runs a structured extraction + verification call (`Mechanisms` / `ContrastAudit` schema) that extracts source-bound `(mechanism, experimental_comparison, limitation)` tuples.
  4. **Evidence Enrichment:** Appends the verified body-text findings directly to that paper's `snippet` / `context` field in `retrieval.sources` (marked `[Verified Full-Text Extract]`), so both Stage 2 (`sem_filter`/`sem_topk`) and Stage 3 (`generate_intro_section`) see the deep evidence without modifying DeepScholar's synthesis prompt format.

---

## 4. End-to-End Integration with Stage 2 and Stage 3

A key lesson from `v1`–`v3` is that Stage 1 improvements must survive Stage 2 (`sem_filter` + `sem_topk`) to impact the final report:

1. **Enriched Paper Context (`context` Augmentation):**
   - When `read_fulltext` extracts verified mechanisms and quantitative comparisons from a paper, that structured extract is appended to the paper's `snippet` in `retrieval.sources`.
   - Consequently, LOTUS `sem_filter` and `sem_topk` evaluate the paper with its concrete findings attached, and `generate_intro_section` receives those exact numbers inside the source table.
2. **Specialist Evidence Pinning:**
   - Papers explicitly audited by `read_fulltext` or the `contrast` verification pass (up to 5 papers) are marked as `pinned_urls`.
   - After `sem_filter` + `sem_topk` runs, any `pinned_urls` that passed relevance filtering are guaranteed inclusion within the `<= 30` final source cap.
3. **Selective Round Draft (`v3` Carryover):**
   - As validated in `v3`, `generate_section_summary` is called only on `selected_urls` plus the structured specialist notes (`round_notes`), preventing unfiltered noise from diluting `<Existing section content>`.

---

## 5. Budget and Acquisition Accounting under `MatchedLedger`

In `matched-300k-v3`, `mot` consumed **142,089 tokens** out of the **300,000-token** ceiling (`275,000` pre-synthesis cap + `25,000` synthesis reserve), leaving **~133,000 tokens of pre-synthesis headroom**.

To keep the comparison strictly fair across all arms:
- **Acquisition Budget (`acquire_query`):** Every external source-discovery or full-text fetch call (`arxiv_search`, `citation_hop`, or `read_fulltext`) counts as 1 acquisition action against the hard cap of **$\le 4$ acquisition actions per question**.
  - *Example allocation:* Round 1 runs `2 × arxiv_search` (2 actions); Round 2 runs `1 × citation_hop` + `1 × read_fulltext` (2 actions) $\to$ **4 total external acquisition actions**, matching `deepscholar`'s 4 searches.
- **Token Budget (`MatchedLedger`):**
  - `2 × arxiv_search` + `1 × citation_hop` + `1 × read_fulltext` (2 seed papers, ~6k tokens each) + selective `generate_section_summary` $\approx$ **80k–95k search tokens**.
  - Stage 2 `sem_filter` + `sem_topk` $\approx$ **50k–60k tokens**.
  - Stage 3 `generate_intro_section` $\approx$ **4k–10k tokens**.
  - **Projected Total:** **~140k–165k tokens**, well inside the 300,000-token ceiling with zero fallback truncation.

---

## 6. Alignment with the Three Target Benchmarks

| Benchmark | Primary Evaluation Metric | How `MoT-Het` Directly Improves Score |
|---|---|---|
| **DeepScholar-Bench** | `reference_coverage`, `document_importance`, organization & nugget coverage | **`citation_hop`** traverses the citation graph around top Round 1 papers to recover canonical references missed by lexical arXiv queries. |
| **ResearchQA** | 8+ item expert rubric coverage (`compute_coverage.py`) | **`read_fulltext`** + **`mechanism`/`contrast` extraction** pulls concrete mechanisms, quantitative comparisons, and operating trade-offs out of paper bodies that 150-word abstracts omit. |
| **DeepResearch Bench II** | Fine-grained content-specific rubrics + factual citation verification | **Evidence pinning + full-text enrichment** grounds claims in verified experimental sections while maintaining `0` out-of-pool citations. |

---

## 7. Required Comparison Arms and Ablation Matrix

This design satisfies all comparison requirements in the project specification while isolating each architectural contribution:

1. **`simple` (Simple RAG Baseline):**
   - Single-pass query generation ($\le 4$ `arxiv_search` calls), no multi-round routing, no semantic filter/rank (first $\le 30$ sources), native synthesis.
2. **`deepscholar` (Reference Baseline):**
   - Unmodified `DeepScholar-base`: 2 rounds $\times$ 2 `arxiv_search` queries + unfiltered `generate_section_summary` + native `sem_filter` / `sem_topk` + native synthesis.
3. **`mot_het` (Proposed System — Heterogeneous MoT):**
   - 2-round router with all three tools (`arxiv_search`, `citation_hop`, `read_fulltext`), specialist extraction/audit, selective draft conditioning (`v3`), and evidence pinning into Stage 2/3.
4. **`mot_abstract_only` (Primary Ablation — Homogeneous Abstract-Only MoT, i.e., `mot v3`):**
   - Identical router, specialist schemas (`broad`/`mechanism`/`contrast`), and selective draft conditioning (`v3`), but **with `citation_hop` and `read_fulltext` removed** (restricted to `arxiv_search` abstracts only).
5. **`mot_no_specialization` (Secondary Ablation — Router Without Role/Tool Specialization):**
   - Identical 2-round delegation loop forced to generic `broad` abstract search only.

Comparing **`mot_het` vs. `mot_abstract_only` (`v3`) vs. `mot_no_specialization` vs. `deepscholar`** cleanly separates:
- the gain from **role-specialized coordination & selective drafting** (`mot_abstract_only` vs. `mot_no_specialization`), and
- the gain from **true tool heterogeneity — graph recall + full-text depth** (`mot_het` vs. `mot_abstract_only`).

---

## 8. Minimal Implementation Plan

1. **Provider Adapters (`experiments/deepscholar_baseline/retrieval.py`):**
   - Add `citation_hop(arxiv_id, end_date)` (paced OpenAlex/S2 lookup returning normalized arXiv rows with pre-cutoff filtering).
   - Add `fetch_fulltext_sections(arxiv_id)` (paced arXiv HTML / PDF parser returning bounded `Methods`/`Results`/`Limitations` text chunks).
2. **Router & Tool Execution (`experiments/deepscholar_baseline/comparison.py`):**
   - Extend `Task` schema with `tool: Literal["arxiv_search", "citation_hop", "read_fulltext"]` and optional `seed_url: str | None`.
   - Enforce `ablate_tools=True` for `mot_abstract_only` (coercing `tool="arxiv_search"`) and `ablate_roles=True` for `mot_no_specialization`.
   - Append verified `read_fulltext` extracts to `retrieval.sources[url]["snippet"]` and preserve `pinned_urls` across `module.filter`.
3. **Unit & Offline Verification (`experiments/deepscholar_baseline/tests/`):**
   - Add deterministic offline tests verifying `acquire_query()` accounting across all 3 tools, pre-cutoff filtering on `citation_hop`, token-bounded section slicing on `read_fulltext`, and evidence pinning.
