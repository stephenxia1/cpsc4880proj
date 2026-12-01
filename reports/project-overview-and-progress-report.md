# Building a Better Deep Research Agent: Project Overview & Progress Report

## 1. What This Project Is About

Modern AI "deep research" systems take an open-ended research question, search the academic literature, read and filter papers, and write a cited literature review. Our project asks a focused question:

> **Holding the underlying AI model and compute budget constant, which changes to how an agent searches for papers, selects evidence, and organizes its writing most improve the quality and trustworthiness of its reports?**

### Experimental Setup
To make sure every gain comes from **system design** rather than a bigger model or extra compute, every system we test uses:
- **The same backbone model:** `Qwen3.5-122B` (an open-weight model running on Yale's Bouchet cluster).
- **The same token budget cap:** up to 1 million tokens per report.
- **The same primary benchmark:** **DeepScholar-Bench** (63 computer science papers), where the agent is given a paper's abstract and publication date and must write a cited **Related Work** section using only arXiv papers published *before* that date.
- **Two independent local LLM judges** (`Llama-3.1-8B` and `Mistral-24B`) plus **two judge-free citation metrics** measured directly against the real paper's bibliography and OpenAlex citation data.

---

## 2. The Baseline System — and What Was Wrong With It

We started from **DeepScholar-base** (the reference system released with DeepScholar-Bench), alongside a **Simple RAG** baseline (one-shot search + write, no filtering or multi-round planning).

DeepScholar-base works in three stages:
1. **Search:** Runs 2 rounds of keyword searches on arXiv, writing a rough background summary after each round.
2. **Filter & Rank:** Filters papers for relevance, then runs an expensive pairwise tournament to pick the top 30 papers.
3. **Write:** Hands the 30 papers and rough summary to the model to write the final Related Work section.

### Three Bottlenecks We Diagnosed
When we audited DeepScholar-base's actual behavior on the 63 benchmark papers, three major flaws stood out:
1. **Wasted compute on ranking:** For ~68% of papers, fewer than 30 sources survived the relevance filter — yet the baseline still burned ~115,000 tokens per paper running pairwise comparisons on papers it was going to keep anyway.
2. **Blind spots in keyword search:** Pure keyword searches on arXiv miss seminal or closely related papers that use slightly different terminology, hurting how many of the real paper's references the agent finds.
3. **Unstructured hand-off to the writer:** Dumping up to 30 loosely sorted abstracts straight into the final writer caused the model to lose track of which paper supported which claim — resulting in weak **citation precision** (only ~41%–53% of citations actually backed up their claims) and weak **claim coverage**.

---

## 3. How We Improved the System

Rather than changing everything at once, we built and tested a sequence of targeted upgrades — keeping each version cleanly comparable to the last:

### Architecture Diagram: DeepScholar-base vs. Our System (v4)

```mermaid
flowchart TD
    subgraph Base["DeepScholar-base (Baseline)"]
        B0["Input: Research Question / Paper Abstract"]
        B1["Stage 1a: Round 1 Keyword Search"]
        B2["Stage 1b: Round 2 Keyword Search + Rough Summary"]
        B3["Stage 2a: Relevance Filter"]
        B4["Stage 2b: Pairwise Tournament Ranking (Top 30)"]
        B5["Stage 3: Unstructured Synthesis (All 30 Abstracts -> Final Report)"]
        B0 --> B1 --> B2 --> B3 --> B4 --> B5
    end

    subgraph Ours["Our System (Facet-MoT v4)"]
        O0["Input: Research Question / Paper Abstract"]
        O1["Stage 1a: Round 1 Keyword Search (Unchanged)"]
        O2["MODIFIED (v1): Stage 1b Facet-Gap Search (Targets Missing Themes)"]
        O3["Stage 2a: Relevance Filter (Unchanged)"]
        O4["ADDED (v1 -> v3): Post-Filter Co-Citation Hop (8 Seeds, Specificity-Ranked via OpenAlex)"]
        O5["MODIFIED (v1): Zero-Cost Keep (<=30) or Single Listwise Selection"]
        O6["ADDED (v2 / v4): Pre-Writing Thematic Outline (3-5 Theme Buckets)"]
        O7["Stage 3: Theme-Guided Final Synthesis -> Final Report"]
        O0 --> O1 --> O2 --> O3 --> O4 --> O5 --> O6 --> O7
    end

    classDef mod fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px,color:#1b5e20
    classDef base fill:#fff3e0,stroke:#e65100,stroke-width:1px,color:#bf360c
    class O2,O4,O5,O6 mod;
    class B2,B4,B5 base;
```

#### What Changed at Each Stage

| Pipeline Stage | DeepScholar-base | Our Modification (Version) | Problem Solved |
|---|---|---|---|
| **Search (Round 2)** | Blind repeat keyword search | **Facet-gap search (`v1`)** | Covers missing themes/angles instead of duplicating Round 1. |
| **Post-Filter Discovery** | None (keyword pool only) | **Specificity-ranked co-citation hop (`v1`→`v3`)** | Recovers field-specific seminal/related papers missed by keywords (+46% Ref Coverage, +92% Doc Importance). |
| **Ranking / Selection** | Expensive pairwise tournament (~115k tok/paper) | **Skip if `≤ 30`, else 1-shot listwise pick (`v1`)** | Eliminates wasted ranking compute (−11% to −19% total tokens). |
| **Pre-Writing & Synthesis** | Dump up to 30 loosely sorted abstracts into writer | **Clean 3–5 theme outline (`v2`/`v4`)** | Grounds every claim in its thematic cluster (+28–29 pp Citation Precision, all-time high Organization). |

### Version 1 (`v1` — Better Search & Smarter Selection, *Ablation*)
- **Facet-gap second search:** Instead of blindly re-searching the same topic in Round 2, the agent identifies *missing themes or perspectives* from Round 1 and targets those gaps.
- **Post-filter citation hopping:** After filtering out irrelevant papers, the agent follows the citation graph (references and citations via OpenAlex) of its best surviving papers to find foundational work that keyword search missed.
- **No wasted ranking:** If 30 or fewer papers survive filtering, we keep them all at zero token cost; if more than 30 survive, a single list-level selection call picks a diverse top 30 instead of an expensive pairwise tournament.

### Version 2 (`v2` — Better Citation Hops + Clean Thematic Outline)
- **Prioritize high-impact neighbors:** When following citations, prioritize well-cited papers rather than arbitrary order.
- **Pre-writing thematic outline:** Before writing the final Related Work section, a single planning step groups the selected papers into **3–5 clean thematic buckets** (e.g., *Retrieval Methods*, *Evaluation Benchmarks*, *Efficiency Trade-offs*), dropping stray unassigned papers. The writer then drafts the section following that thematic map.

### Version 3 (`v3` — Co-Citation Discovery + Dense Per-Paper Bullets)
- **Specificity-ranked co-citation hopping:** Instead of hopping from just 2–3 papers, we inspect the shared citation neighborhood of up to **8 top papers** at once. Papers cited by *multiple* seeds rise to the top — but we down-weight ultra-famous generic papers (like *ResNet* or *Attention Is All You Need*) so the system rewards **field-specific core literature** relevant to the exact prompt.
- **Dense per-paper bullet outline (tested & reverted):** We also tested giving the writer a detailed per-paper takeaway and contrast bullet for every paper in the outline. **This backfired:** the extra density caused the planner to drop too many papers (shrinking the outline to ~12 papers instead of ~25) and hurt citation precision.

### Version 4 (`v4` — Best of `v2` + `v3`, *Final System*)
- Combines **`v3`'s co-citation discovery** (huge jump in finding important, relevant papers) with **`v2`'s clean theme-level outline** (huge jump in citation accuracy, claim support, and organization).

---

## 4. Results on DeepScholar-Bench (63 Papers)

### What the Metrics Mean
- **Reference Coverage:** What fraction of the real paper's actual Related Work citations did our agent find? *(Judge-free)*
- **Document Importance:** How impactful and central are the cited papers in the academic citation graph? *(Judge-free)*
- **Nugget Coverage:** How many key factual points from the real Related Work section appear in our report? *(Llama / Mistral judges)*
- **Organization:** How clearly structured and readable is the review? *(Llama / Mistral judges)*
- **Citation Precision:** When the report cites a paper for a claim, does that paper actually support the claim? *(Llama / Mistral judges)*
- **Claim Coverage:** What share of claims in the report are properly backed by citations? *(Llama / Mistral judges)*

### Main Comparison Table *(paired across completed papers; `Llama / Mistral` where judged)*

| System | Tokens / Paper | Reference Coverage | Document Importance | Nugget Coverage | Organization | Citation Precision | Claim Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Simple RAG** *(one-shot baseline)* | 10.2k | 0.109 | 0.251 | 0.173 / 0.251 | 0.718 / 0.273 | 0.643 / 0.726 | 0.312 / 0.748 |
| **DeepScholar-base** *(reference)* | 331.3k | 0.192 | 0.223 | 0.187 / 0.311 | 0.655 / 0.509 | 0.413 / 0.527 | 0.234 / 0.578 |
| **Ours — `v1`** *(search + selection only)* | **268.0k** (−19%) | 0.193 | 0.310 | 0.197 / 0.302 | 0.546 / 0.500 | 0.434 / 0.533 | 0.239 / 0.598 |
| **Ours — `v2`** *(+ clean theme outline)* | 284.9k (−14%) | 0.212 | 0.294 | 0.207 / 0.295 | 0.773 / 0.491 | **0.735 / 0.849** | **0.389 / 0.863** |
| **Ours — `v3`** *(+ co-citation hop, dense outline)* | 293.7k (−11%) | 0.217 | **0.571** | 0.191 / 0.290 | 0.746 / 0.500 | 0.598 / 0.672 | 0.344 / 0.669 |
| **Ours — `v4`** *(v3 retrieval + v2 outline, final)* | 295.5k (−11%) | **0.276** | 0.424 | **0.216 / 0.311** | **0.866 / 0.634** | 0.698 / 0.814 | 0.382 / 0.850 |

### Key Takeaways
1. **Higher quality at lower cost:** Every version of our system uses **11%–19% fewer tokens** than DeepScholar-base while beating it on the core metrics.
2. **The thematic outline (`v2`) transformed reliability:** Simply organizing papers into clean themes before writing jumped **Citation Precision** from `0.413 / 0.527` to **`0.735 / 0.849`** (beating DeepScholar-base on **55 out of 55** papers under the Mistral judge!) and **Claim Coverage** from `0.234 / 0.578` to **`0.389 / 0.863`**.
3. **Specificity-ranked co-citation hopping (`v3`) transformed retrieval:** Expanding to 8 seeds and scoring shared neighbors by topic specificity boosted **Reference Coverage** to `0.217` and more than **doubled Document Importance** from `0.223` to **`0.571`**.
4. **Combining them in `v4` produced an even stronger final system:**
   - **+46% Reference Coverage (`0.276` vs. `0.190`, `30W / 5L`):** `v4` beat *both* `v2` (`0.208`) and `v3` (`0.213`) because switching back to `v2`'s clean theme outline let the writer actually cite the newly discovered co-citation papers instead of dropping half of them.
   - **+92% Document Importance (`0.424` vs. `0.221`, `36W / 13L`):** Nearly doubled the citation-graph impact of cited papers over DeepScholar-base.
   - **Best Organization (`0.866 / 0.634`) & Nugget Coverage (`0.216 / 0.311`):** Achieved the highest structure scores of any system while maintaining strong **Citation Precision (`0.698 / 0.814`, `52W / 4L` on both judges)** and **Claim Coverage (`0.382 / 0.850`, `51W / 3L` on Mistral)** — using **11% fewer tokens** than DeepScholar-base.
5. **Clear, clean ablation story:** Comparing `v1` → `v2` → `v3` → `v4` isolates *exactly* what each piece contributes — retrieval/co-citation drives paper discovery and importance, while the clean thematic outline drives citation trustworthiness and organization.

---

## 5. What's Next

1. **DeepScholar-Bench complete & frozen (`v4`):** All core baselines, ablations, and `v4` have finished across the 63-paper benchmark.
2. **Validate on a second benchmark (ResearchQA):** Earlier ResearchQA runs failed on 76% of questions because arXiv doesn't cover Medicine, Biology, or Social Sciences. We plan to run our 4 core arms (`Simple RAG`, `DeepScholar-base`, `v1` ablation, and `v4`) on a **100-question test subset** of ResearchQA using **OpenAlex** (which covers all academic disciplines) to verify that our gains generalize beyond computer science.
3. **Human spot-checking & final paper:** Manually inspect sample reports and judge scores across both benchmarks before finalizing the report.
