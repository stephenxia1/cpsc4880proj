# Citation-Hop Depth Sweep (`matched-300k-hop-v1`): Design

**Status:** design frozen and offline-verified; live runs pending on Bouchet. The results
tables are generated into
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
(`releases/matched-300k-hop-v1-*`), on the same hardware type. This matters because the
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

From `results/retained-matched-300k-hop-v1/REFERENCE.json`:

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
