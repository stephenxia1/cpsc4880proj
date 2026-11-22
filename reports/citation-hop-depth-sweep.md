# Citation-Hop Depth Sweep (`matched-300k-hop-v2`): Design

**Status:** complete. The v2 sweep (2026-11-21) finished all seven arms on Bouchet, and all
four local judges scored them; results and findings are in section 8. In the v1 attempt the
baselines completed but every hop run stopped on Semantic Scholar rate limits (section 7).
The raw tables are generated into
[`citation-hop-depth-sweep-results.md`](./citation-hop-depth-sweep-results.md) by
`experiments/deepscholar_quality/summarize_sweep.py` when the sweep finishes.

## 1. Question

With the search budget held fixed, does letting the model **follow citations**, instead of
issuing more keyword searches, change the evidence a DeepScholar-base report is built on, and
the report's rubric coverage? And how much does the **maximum hop depth** matter: citation (1),
citation of a citation (2), or one more link (3)?

## 2. What changes: the `mot_hop` arm

`mot_hop` is the MoT v3 coordinator
([architecture report](./deepscholar-mot-architecture-and-preliminary-results.md)) with
round 2's arXiv searches replaced by citation hops.

1. **Round 1:** the router delegates one arXiv search task. A specialist (broad, mechanism or
   contrast) reads up to 50 abstracts and selects up to 10, exactly as in `mot`.
2. **Round 2:** the router spends up to three hops, one at a time. Each hop:
   1. The router picks one *selected* paper whose depth is below the maximum and that hasn't
      been followed yet, plus a specialist workflow.
   2. The harness admits the arXiv papers that paper cites. Their depth is the seed's depth
      plus one.
   3. The specialist reads those papers exactly as it reads search results, and its
      selections become candidate seeds one link deeper.
3. **Filtering, ranking and writing** are DeepScholar-base's own `sem_filter`, `sem_topk` and
   `generate_intro_section`, unchanged and shared by every arm.

- **Depth:** search results are depth 0. A paper reached more than one way keeps its
  smallest depth.
- **Data:** reference lists come from the Semantic Scholar graph. Each cited paper's title,
  abstract and date come from arXiv, so hop results pass the same blocked-source and date
  checks as search results.
- **Direction:** only backward references are followed, never forward citations, so a hop
  can't reach a paper newer than its seed.
- **Implementation:** `experiments/deepscholar_baseline/comparison.py` (`hop_round`) and
  `retrieval.py` (`citation_hop`).

## 3. Arms and what is held fixed

All seven arms are regenerated in this sweep from bundles frozen at one commit
(`releases/matched-300k-hop-v2-*`), on the same hardware type. This matters because the
question has no date cutoff: arXiv returns today's results, so re-scoring the November v3
answers would mix corpus drift into the comparison.

| Arm | Search / coordination | Acquisition actions |
|---|---|---|
| `deepscholar` | Native recursive search: 2 rounds × 2 queries | 4 searches |
| `simple` | One-shot ≤ 4 queries; no filter/rank (first 30 sources) | ≤ 4 searches |
| `mot` | MoT v3: 2 rounds × ≤ 2 specialist search tasks | 4 searches |
| `mot_no_specialization` | Same router, every task forced to `broad` | 4 searches |
| `mot_hop_d1` | 1 search task, then ≤ 3 hops, max depth 1 | 1 search + ≤ 3 hops |
| `mot_hop_d2` | same, max depth 2 | 1 search + ≤ 3 hops |
| `mot_hop_d3` | same, max depth 3 | 1 search + ≤ 3 hops |

Held fixed for every arm:
- Qwen3-8B (snapshot `b968826…`, thinking off, temperature 0) served by vLLM 0.19.1 on one
  RTX PRO 6000 Blackwell.
- A 300k-token ceiling with 25k reserved for writing.
- At most 4 acquisition actions (a search and a hop each count as one), at most 50 results
  per action, and at most 30 final sources.
- The same native filter, ranker and writer.

The three hop arms differ **only** in `max_hop_depth`. Depth is a limit, not a target: a
router that keeps choosing shallow seeds stays shallow.

## 4. Measurements

From `results/retained-matched-300k-hop-v2/REFERENCE.json`:

- **Quality:** ResearchQA 8-item rubric coverage from four local judges (Qwen3-8B, Phi-4,
  Selene-Llama-3.1-8B, Mistral-Small-24B). They use the official `compute_coverage.py` with
  `call_gpt` swapped for a local model, the same protocol as v1–v3.
- **Evidence:**
  - pool size before filtering, and final sources;
  - for hop arms, papers per depth in the pool and among the final sources (does
    deeper evidence survive the native filter and ranker?);
  - hops executed, deepest depth reached, and whether the hop phase ran out of eligible
    seeds.
- **Citations:** arXiv links in the narrative, distinct cited papers, and cited papers
  outside the final sources.
- **Cost:** total tokens, model calls, physical retrieval attempts and pipeline seconds.
  Equal ceilings don't imply equal spend, so tokens are reported alongside quality.

## 5. How to read the results

- **One question, one replicate.** A single rubric step moves coverage by 3.125 points, and
  in v1–v3 the four judges disagreed on the ranking of arms. Treat a difference as a signal
  only if it is consistent across most judges and accompanied by an evidence-level
  difference, such as deeper papers reaching the final sources.
- **Evidence question:** do hops add papers the native filter keeps, and does depth 2 or 3
  add any beyond depth 1? Compare `final_source_depth_counts` across the three hop arms.
- **Quality question:** do the hop arms move rubric coverage relative to `mot` (same
  coordinator, searches instead of hops) and to `deepscholar`?
- **Next step for a real claim:** a positive single-question signal should be followed by
  the multi-question development set before any conclusion, as the architecture report's
  next steps already plan for MoT.

## 6. Reproduce

From a git checkout of `claude/tender-gauss-iel9s5` on Bouchet, with `.env` (`S2_API_KEY`) and
`scripts/local.sh`:

```bash
mkdir -p logs && PLAN=scripts/plans/hop_sweep.sh sbatch --mem=8G --cpus-per-task=2 scripts/slurm/driver.sbatch
```

The plan (`scripts/plans/hop_sweep.sh`) prepares its own prerequisites, verifies the frozen
bundles, and runs one GPU job per arm and one per judge. It then writes the reference files
and the results tables. Rerunning skips completed work.

## 7. Attempt history and observations so far

### v1 (`matched-300k-hop-v1`, 2026-11-20)

- **Baselines:** all four completed and were scored by all four judges. The judge rubric file
  matched the v1–v3 file byte for byte (`rubric_matches_recorded_runs: true`).
- **Hop arms:** all six attempts (three depths, two attempts each) stopped with
  `GuardError: Provider unavailable: semantic_scholar (429)`. The keyed Semantic Scholar
  requests were throttled, and the harness treated a 429 as terminal, as it does for arXiv.
- **v2 changes:**
  - Semantic Scholar 429s get up to five audited, charged retries (about two minutes in
    total) before stopping. arXiv 429s stay terminal.
  - Specialist and hop-router response schemas only admit IDs that exist.
  - The plan logs one Semantic Scholar request with the run's credentials before any GPU
    job, and offers an unkeyed mode.

Baseline numbers from the v1 run log; these artifacts were not committed:

| Arm | Tokens | Pool → final | Qwen3-8B | Phi-4 | Selene | Mistral |
|---|---:|---:|---:|---:|---:|---:|
| deepscholar | 122,622 | 111 → 4 | 100.00 | 71.88 | 84.38 | 71.88 |
| simple | 10,505 | 154 → 30 | 87.50 | 65.62 | 87.50 | 62.50 |
| mot | 171,503 | 156 → 5 | 84.38 | 37.50 | 87.50 | 75.00 |
| mot_no_specialization | 133,142 | 96 → 4 | 75.00 | 62.50 | 68.75 | 43.75 |

### Observations that shape how v2 should be read

- **Run-to-run drift is large.** Against v3 four days earlier, `mot` fell from 62.50 to 37.50
  under Phi-4, and its token use rose from 142k to 172k. The same harness gets different
  arXiv results on a question with no date cutoff. Hop arms should be compared only with the
  baselines from the same sweep.
- **Little of this question's literature is on arXiv.** Across the top 12 arXiv search
  results for the question, 11 of 381 references (3%) resolve to arXiv papers. Hops can only
  admit arXiv papers, because every arm uses arXiv evidence only. So each hop here adds at most
  a few papers (0–3 in a live check), and depth beyond 1 has little to follow. On this
  question the sweep mainly measures whether a few citation-linked papers survive the native
  filter and change the report. For the control paper "Attention Is All You Need", 30 of 41
  references are on arXiv, so the depth effect is better tested on a question whose
  literature lives on arXiv (such as DeepScholar-Bench).

## 8. Results (v2)

All seven arms completed on the same day, at one commit, on RTX PRO 6000 Blackwell nodes.
All four judges used the same rubric file as v1–v3 (SHA-256 `250cfe8d…`). Source:
[`results/retained-matched-300k-hop-v2/REFERENCE.json`](../results/retained-matched-300k-hop-v2/REFERENCE.json).

| Arm | Tokens (% of DeepScholar) | Pool → final | Words | Qwen3-8B | Phi-4 | Selene | Mistral | 4-judge mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| deepscholar | 122,842 (100%) | 112 → 4 | 707 | 90.62 | 68.75 | 71.88 | 78.12 | 77.34 |
| simple | 10,505 (9%) | 154 → 30 | 474 | 87.50 | 65.62 | 87.50 | 62.50 | 75.78 |
| mot | 171,573 (140%) | 156 → 5 | 706 | 84.38 | 50.00 | 93.75 | 68.75 | 74.22 |
| mot_no_specialization | 133,953 (109%) | 96 → 5 | 652 | 75.00 | 62.50 | 68.75 | 46.88 | 63.28 |
| mot_hop_d1 | 64,813 (53%) | 53 → 4 | 443 | 100.00 | 53.12 | 93.75 | 65.62 | 78.12 |
| mot_hop_d2 | 69,530 (57%) | 58 → 4 | 439 | 93.75 | 71.88 | 93.75 | 65.62 | 81.25 |
| mot_hop_d3 | 72,288 (59%) | 58 → 5 | 444 | 96.88 | 65.62 | 93.75 | 65.62 | 80.47 |

What the hops did, step by step (identical for d2 and d3):

| Arm | Hop 1 (seed depth → returned) | Hop 2 | Hop 3 | Pool per depth | Final sources per depth |
|---|---|---|---|---|---|
| mot_hop_d1 | d0 → 0 papers | d0 → 3 | d0 → 0 | d0: 50, d1: 3 | d0: 4 |
| mot_hop_d2 | d0 → 0 | d0 → 3 | d1 → 5 | d0: 50, d1: 3, d2: 5 | d0: 4 |
| mot_hop_d3 | d0 → 0 | d0 → 3 | d1 → 5 | d0: 50, d1: 3, d2: 5 | d0: 5 |

### Findings

1. **Citation hops added almost no evidence on this question, and none of it reached the
   report.** Most hops from search results found no cited paper on arXiv (2 of 3 in d1, 1 of
   2 in d2 and d3), consistent with only 3% of this question's references being on arXiv
   (section 7). The
   hops admitted 3 papers (d1) or 8 (d2, d3). Every final source in all three hop arms is a
   depth-0 search result: no hop-found paper survived DeepScholar's native filter and ranker.
2. **Raising the depth limit changed the path only where a deeper seed existed.** With depth 2
   allowed, the router followed a depth-1 paper on its third hop (5 more papers). With depth 3,
   it took exactly the same path: hop 1 came back empty, so the three-hop budget ran out at
   depth 2 (depth 3 needs all three hops to find papers). So d2 and d3 differ only by
   run-to-run noise. That gives a direct noise estimate: the same
   retrieval path produced 4 vs 5 final sources and judge differences of up to 6.25 points.
3. **The hop arms were the cheapest multi-step arms, at similar or better judged coverage.**
   They used 53–59% of DeepScholar's tokens and 38–42% of MoT's, because a hop returns 0–5
   papers where a search returns 50, which shrinks the filter/rank stage (31–35k tokens versus
   53–82k). Their four-judge means (78.1–81.3) are the highest in the sweep, but no arm leads
   under every judge. The leaders were hop arms under Qwen3-8B, d2 then DeepScholar under
   Phi-4, MoT under Selene, and DeepScholar under Mistral. The answers are also about a third
   shorter (≈440 words versus 650–710).
4. **Judge noise is as large as most of the differences.** The `mot` answer text was
   byte-identical in v1 and v2 (same SHA-256), yet Phi-4 scored it 37.50 and then 50.00,
   Selene 87.50 then 93.75, and Mistral 75.00 then 68.75. The `simple` answer, also identical,
   scored identically. A likely source is the judge's format-retry path, which re-asks at
   temperature 0.2 when the first reply cannot be parsed. Differences of one or two rubric
   steps (3–12 points) are not evidence on their own.

### Interpretation

On this question, a `mot_hop` arm is effectively **MoT with one search plus a draft built from
a smaller, more focused pool**. Its reports were judged as well as or better than the
four-search arms at about half the cost, but the citation hops are not what made them better:
no hop-found evidence reached the final sources. The depth question remains open; this
question cannot answer it because its literature is mostly off arXiv.

### Next steps

1. **Separate "fewer searches" from "hops":** add a control with one search and no hops (the
   same round 1 and draft as `mot_hop`). If it matches the hop arms, the gain comes from the
   smaller pool, not from citation hopping.
2. **Test depth where references resolve:** run the d1–d3 sweep on DeepScholar-Bench, whose
   arXiv-only computer-science literature is heavily cited on arXiv. For example, 30 of 41
   references of "Attention Is All You Need" resolve to arXiv.
3. **Replicate:** use several development questions, and at least two judge passes per
   answer, before treating any one-to-two-step coverage difference as real.

### Would finding cited papers by title help?

Hops admit a cited paper only when Semantic Scholar links it to an arXiv ID. If many cited
papers were on arXiv without that link, searching arXiv by title would recover them. Tested on
the references of the same 12 top search results (2026-11-22):

- **The title search works.** It recovered 40 of 41 references whose arXiv IDs were already
  known (this question's 11, plus the control paper's).
- **But it found nothing genuinely new here.** Of the 355 references without an arXiv ID, only
  one title matched (similarity ≥ 0.9), and that was a 2021 paper by different authors reusing
  the title of a 2019 *Nature Energy* article: a false positive.
- **This question's references really are off arXiv.** They are mostly in engineering
  journals (*Applied Thermal Engineering*, *Energy*, *IEEE Transactions on Vehicular
  Technology*, *Journal of Energy Storage*).

Resolving references by title would not change this sweep. It could still be a fallback on
literatures where Semantic Scholar misses arXiv links, but only with an author and year check,
since titles alone collide.

### Process notes

- **Semantic Scholar throttling:** the key was throttled (429) in v1. In v2, the bounded
  retry rescued every hop run: the request counts imply 2, 6 and 3 retries for d1, d2 and d3.
- **Keyed status:** the hop runs used the key (`citation_graph_keyed: true`). The plan's
  unkeyed switch was undone inside each job by `mot.env` reloading `.env`. The plan now sets
  the key to an empty value instead, which survives the reload.
- **Watcher:** these v2 results were summarized and pushed by the Bouchet watcher (request
  `002-hop-v2`; see `cluster/runs/`).

