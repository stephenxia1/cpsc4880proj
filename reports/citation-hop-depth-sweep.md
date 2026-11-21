# Citation-Hop Depth Sweep (`matched-300k-hop-v2`): Design

**Status:** v2 is frozen and offline-verified, with live runs pending on Bouchet. In the v1
attempt the baseline arms completed but every hop run stopped on Semantic Scholar rate limits
(section 7). The results tables are generated into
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

