# Citation-Hop Depth Sweep (`matched-300k-hop-v2`): Design

**Status:** complete. The v2 sweep (2026-11-21) finished all seven arms on Bouchet, and all
four local judges scored them; results and findings are in section 8. Section 9 adds an
arXiv-heavy question and wider corpora. Section 10 makes depth a real variable with a forced
chain, adds a one-search control and three replicates per arm, and gives the answer to the
depth question: beyond one link, depth adds little evidence and no measurable coverage. Section 11
is a pre-registered follow-up on eight more questions: no difference was detectable, because
pipeline failures (28 of 64 runs) left only three or four questions per comparison. Section 12
diagnoses and fixes those failures; all six failed cells it retried now complete. In the v1 attempt the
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


## 9. Follow-up: an arXiv-heavy question and wider corpora (2026-11-22)

All runs below were requested through the Bouchet watcher (`cluster/requests/`) and summarized
automatically. Per-sweep tables are in [`reports/sweeps/`](./sweeps/).

### 9.1 What changed

- **Verified title fallback.** A cited paper without a Semantic Scholar arXiv link is looked up
  on arXiv by title. It is admitted only if the titles match closely, the first author's
  surname appears among the arXiv paper's authors, and the years are within two.
- **Wide corpora.** With `corpus: semantic_scholar` or `corpus: openalex`, every arm's search
  and every hop draws on that index's papers with abstracts, arXiv or not, so no arm sees
  evidence the others cannot.
- **An arXiv-heavy question.** "How do causation-based methods like ablation determine and
  assess the significance of neurons in deep NLP models?" (ResearchQA validation row
  `237353268-s8`, outside the 50-question development sample).
  - It was chosen from question text and field only; the rubric was not read.
  - 61% of the references of its top arXiv results are on arXiv, against 3% for the battery
    question.
  - The survey it was written from (arXiv 2108.13138) is blocked by URL and title in every arm.
- **Robustness fixes found along the way:**
  - List lengths are capped in the response schemas.
  - A specialist reply cut off at the output cap becomes an audited empty step instead of a
    failed run (it recurred deterministically for one arm).
  - Arms that fail before generating are retried once, and failed attempts' logs reach the
    repo.

### 9.2 The neuron-ablation question (arXiv corpus)

v3 (`matched-300k-hop-nlp-v3`) is the first sweep with all seven arms on the final code:

| Arm | Tokens | Pool → final | Final sources from hops | Qwen3-8B | Phi-4 | Selene | Mistral | 4-judge mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| deepscholar | 131,090 | 117 → 7 | – | 82.14 | 35.71 | 67.86 | 50.00 | 58.93 |
| simple | 9,033 | 106 → 30 | – | 50.00 | 28.57 | 64.29 | 39.29 | 45.54 |
| mot | 156,636 | 147 → 4 | – | 67.86 | 28.57 | 75.00 | 50.00 | 55.36 |
| mot_no_specialization | 131,547 | 103 → 5 | – | 82.14 | 42.86 | 64.29 | 64.29 | 63.39 |
| mot_hop_d1 | 168,226 | 134 → 21 | 17 of 21 | 71.43 | 32.14 | 67.86 | 50.00 | 55.36 |
| mot_hop_d2 | 172,237 | 130 → 21 | 17 of 21 | 64.29 | 39.29 | 42.86 | 53.57 | 50.00 |
| mot_hop_d3 | 157,193 | 130 → 19 | 16 of 19 | 75.00 | 50.00 | 75.00 | 60.71 | 65.18 |

v1 and v2 of the same sweep ran the same arms on nearly the same code, which shows how much a
four-judge mean moves between runs:

| Arm | v1 | v2 | v3 | Mean | Spread |
|---|---:|---:|---:|---:|---:|
| deepscholar | 50.89 | — | 58.93 | 54.91 | 8.04 |
| simple | 36.61 | — | 45.54 | 41.07 | 8.93 |
| mot | 55.36 | — | 55.36 | 55.36 | 0.00 |
| mot_no_specialization | 50.89 | 56.25 | 63.39 | 56.85 | 12.50 |
| mot_hop_d1 | 46.43 | 59.82 | 55.36 | 53.87 | 13.39 |
| mot_hop_d2 | — | — | 50.00 | 50.00 | — |
| mot_hop_d3 | 58.93 | 56.25 | 65.18 | 60.12 | 8.93 |

(— marks a run that failed for reasons since fixed.)

**Findings**

1. **On arXiv-heavy literature, citation hops reshape the evidence.** Each hop admitted 22–50
   cited papers. The hop arms ended with 19–21 final sources, 80–85% of them found by hopping,
   against 4–7 for the other multi-step arms. On the battery question, hops contributed none.
2. **The depth limit never bound.** In all nine hop runs across v1–v3, the router followed only
   search results (depth 0 → 1), even when depth 2 or 3 was allowed. Depth 1, 2 and 3 therefore
   took the same kind of path. The depth question cannot be answered with a router that does
   not choose deeper seeds.
3. **No arm is reliably better on judged coverage, except that `simple` is worse.** The same arm
   moves by up to 13 points between runs, and every arm but `simple` (about 41) averages 50–60.
   More, hop-found evidence did not translate into higher rubric coverage on this question.
4. **Hops cost more here.** With dozens of cited papers to filter and rank, the hop arms used
   157–172k tokens, against 131k for DeepScholar and 157k for MoT.

### 9.3 Wider corpora on the battery question

- **Semantic Scholar (`matched-300k-wide-v1`) did not produce a comparison.** Six of seven arms
  stopped on Semantic Scholar 429s (rate limits) despite about four minutes of backoff per
  request. Probes from Bouchet got 429s on a third to two thirds of requests, keyed or not.
- **OpenAlex at 300k (`matched-300k-openalex-v1`) completed four arms.** OpenAlex returned 50
  relevant journal papers with abstracts per search where arXiv had few. But deepscholar, mot
  and mot_no_specialization ran out of the shared 300k ceiling in filter/rank, because OpenAlex
  abstracts are long. About a quarter of cited works carry abstracts in OpenAlex (probe:
  0/12, 18/53, 6/30), so hops add papers here, unlike on arXiv.

| Arm (300k, partial) | Tokens | Pool → final | Final sources by depth | Qwen3-8B | Phi-4 | Selene | Mistral |
|---|---:|---:|---|---:|---:|---:|---:|
| simple | 10,773 | 171 → 30 | – | 87.50 | 65.62 | 84.38 | 68.75 |
| mot_hop_d1 | 242,235 | 72 → 30 | d0: 28, d1: 2 | 96.88 | 81.25 | 90.62 | 78.12 |
| mot_hop_d2 | 222,999 | 80 → 30 | d0: 25, d1: 2, d2: 3 | 96.88 | 81.25 | 93.75 | 81.25 |
| mot_hop_d3 | 231,523 | 80 → 30 | d0: 25, d1: 2, d2: 3 | 96.88 | 84.38 | 90.62 | 81.25 |

- **OpenAlex is the first corpus where a deeper hop happened.** With depth 2 allowed, the third
  hop followed a depth-1 paper and three depth-2 papers reached the final sources.

**OpenAlex at a 600k ceiling (`matched-600k-openalex-v1`), all seven arms.** The ceiling is
shared by every arm and declared for this corpus only. Every arm completed on the first attempt.
The arXiv-corpus column is the same question's v2 sweep (section 8):

| Arm | Tokens | Pool → final | Final sources from hops | Qwen3-8B | Phi-4 | Selene | Mistral | 4-judge mean | arXiv corpus (v2) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| deepscholar | 316,694 | 111 → 30 | – | 96.88 | 75.00 | 87.50 | 84.38 | 85.94 | 77.34 |
| simple | 10,878 | 170 → 30 | – | 96.88 | 75.00 | 81.25 | 81.25 | 83.59 | 75.78 |
| mot | 391,143 | 150 → 30 | – | 71.88 | 59.38 | 87.50 | 68.75 | 71.88 | 74.22 |
| mot_no_specialization | 459,629 | 139 → 30 | – | 87.50 | 75.00 | 81.25 | 62.50 | 76.56 | 63.28 |
| mot_hop_d1 | 232,940 | 89 → 30 | 6 of 30 | 78.12 | 68.75 | 81.25 | 71.88 | 75.00 | 78.12 |
| mot_hop_d2 | 189,163 | 73 → 30 | 2 of 30 | 96.88 | 62.50 | 93.75 | 78.12 | 82.81 | 81.25 |
| mot_hop_d3 | 215,169 | 73 → 30 | 3 of 30 | 81.25 | 65.62 | 81.25 | 71.88 | 75.00 | 80.47 |

Notes:
- **What the hops did.** 0–19 cited works per hop had abstracts, and 2–6 of each hop arm's 30
  final sources came from hops.
- **The router stayed at depth 1 in this run.** In the 300k run it took one depth-2 hop.
- **d2 and d3 differ only by noise.** Both had the same 73-paper pool.

### 9.4 Findings across the follow-up sweeps

1. **Whether hops matter depends on whether the cited literature is reachable.**
   - Battery question, arXiv corpus: hops add nothing (3% of references on arXiv).
   - Battery question, OpenAlex: hops add a few final sources (2–6 of 30).
   - NLP question, arXiv corpus: hops supply most of the final evidence (16–17 of 19–21).
   - The verified title fallback adds little beyond Semantic Scholar's own arXiv links: 0 of
     355 genuine matches on the battery question, a few per 30 on the NLP question.
2. **The maximum depth almost never binds, because the router rarely chooses a deeper seed.**
   - Across twelve completed hop runs with depth ≥ 2 allowed (NLP v1–v3, OpenAlex 300k and
     600k), the router followed a depth-1 paper exactly twice: OpenAlex 300k, at depth limits
     2 and 3.
   - Every other hop started from a search result.
   - So depth 1, 2 and 3 are nearly the same condition for this router. What these sweeps
     measure is "citation hops vs. searches", not depth.
3. **On rubric coverage, no arm is reliably better.**
   - Run-to-run spread for the same arm reaches 13 points on the four-judge mean, as large as
     most differences between arms. One exception: `simple` trails on the NLP question.
   - On the battery question, OpenAlex raised DeepScholar (77 → 86), simple (76 → 84) and
     MoT-without-specialization (63 → 77). The MoT and hop arms stayed within noise of their
     arXiv-corpus scores.
4. **Hops are a cheaper way to fill the second round on wide corpora.**
   - With 50 long OpenAlex abstracts per search, the four-search arms spent 317–460k tokens,
     mostly in filter/rank. The hop arms spent 189–233k at similar coverage.
   - Single-shot `simple` (11k tokens) scored within noise of DeepScholar (317k).
5. **Wide corpora need a provider that can take the load.**
   - Semantic Scholar's unauthenticated and introductory-key rate limits stopped most runs.
   - OpenAlex with a key handled a full sweep, but its long abstracts need a larger token
     ceiling to rank 100+ papers.

### 9.5 Next steps

1. **Make depth a real variable.** Add a hop policy that must follow the deepest eligible seed
   (a forced chain), or more hop actions per question, so depth 2–3 is actually reached. Then
   compare forced-chain vs. router-chosen hops at matched budget.
2. **Replicate before claiming coverage differences.** Run 3+ replicates per arm, or several
   questions. The observed 13-point run-to-run spread swamps most single-run differences.
3. **Separate "fewer searches" from "hops".** Add a one-search, no-hop control. It matters most
   on OpenAlex, where the hop arms' lower cost may simply come from ranking smaller pools.

Section 10 carries out all three.

## 10. Depth as a variable: forced chain, one-search control, replicates (2026-11-22)

This section runs the three next steps of section 9.5:
- **Depth was not really varied.** The router almost never chose a deeper seed.
- **Single runs moved by up to 13 points.**
- **Cost was unexplained.** The hop arms' lower cost on OpenAlex might come only from ranking
  smaller pools.

Both follow-up questions were rerun with a forced-chain policy, a one-search control and three
replicates per arm. Per-run tables:
- [`matched-300k-hop-chain-nlp-v1`](./sweeps/matched-300k-hop-chain-nlp-v1.md)
- [`matched-600k-hop-chain-openalex-v1`](./sweeps/matched-600k-hop-chain-openalex-v1.md)

All 36 runs completed on the first attempt, and all four judges scored every run.

### 10.1 What changed

- **Forced chain (`hop_policy: deepest`).**
  - Each hop is offered only the eligible seeds at the greatest hop depth reached so far.
  - A seed is eligible if a specialist selected it, it has not been followed yet, and it is
    below `max_hop_depth`.
  - So whenever the previous hop yielded a selected paper, the chain goes one level deeper.
  - Only the list of seeds offered differs. The prompt, budgets and everything else match the
    router arms.
  - The default policy (`router`) offers every eligible seed, as before.
- **One-search control (`mot_search1`).**
  - One search and no hops: `hop_actions = max_hop_depth = 0`, and the second round is skipped.
  - It measures what the first round alone yields and costs.
- **Replicates.**
  - Each arm ran three times (`<arm>_r1..r3`), interleaved by replicate, from the same frozen
    bundle.
  - Decoding is at temperature 0, so replicates differ only through serving and provider
    nondeterminism.
- **Arms.** Every hop arm runs one search, then three hops (`seed_searches: 1, hop_actions: 3`):
  - router, depth limits 1, 2 and 3 (`mot_hop_d1/d2/d3`);
  - forced chain, depth limits 2 and 3 (`mot_hop_chain_d2/d3`);
  - the control, `mot_search1`.
- **Token ceiling.** 300k on the arXiv corpus and 600k on OpenAlex, shared by every arm as
  before.

### 10.2 Results

Values are means over three replicates. The 4-judge mean shows the lowest and highest
replicate in parentheses. The last column leaves out Selene, for the reason given in 10.3
finding 5.

**Neuron-ablation question, arXiv corpus, 300k:**

| Arm | Policy | Tokens | Pool → final | Final from hops | Deepest reached | Qwen3-8B | Phi-4 | Selene | Mistral | 4-judge mean (range) | 3-judge mean, no Selene |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| mot_hop_d1 | router | 165,339 | 130 → 18 | 15.3 | 1, 1, 1 | 75.00 | 36.90 | 48.81 | 50.00 | 52.68 (49.1–55.4) | 53.97 |
| mot_hop_d2 | router | 173,465 | 130 → 20 | 16.3 | 1, 1, 1 | 66.67 | 35.71 | 39.29 | 54.76 | 49.11 (43.8–52.7) | 52.38 |
| mot_hop_d3 | router | 168,839 | 130 → 20 | 17.0 | 1, 1, 1 | 63.10 | 44.05 | 50.00 | 54.76 | 52.98 (45.5–57.1) | 53.97 |
| mot_hop_chain_d2 | deepest | 179,000 | 127 → 21 | 17.7 | 2, 2, 2 | 72.62 | 50.00 | 42.86 | 47.62 | 53.27 (50.9–55.4) | 56.75 |
| mot_hop_chain_d3 | deepest | 116,430 | 105 → 8 | 4.3 | 3, 3, 3 | 60.71 | 38.10 | 69.05 | 45.24 | 53.27 (42.9–58.9) | 48.02 |
| mot_search1 | none | 44,069 | 49 → 3 | – | 0, 0, 0 | 58.33 | 28.57 | 71.43 | 46.43 | 51.19 (50.0–52.7) | 44.44 |

**Battery question, OpenAlex corpus, 600k:**

| Arm | Policy | Tokens | Pool → final | Final from hops | Deepest reached | Qwen3-8B | Phi-4 | Selene | Mistral | 4-judge mean (range) | 3-judge mean, no Selene |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| mot_hop_d1 | router | 233,152 | 77 → 30 | 4.3 | 1, 1, 1 | 91.67 | 67.71 | 92.71 | 80.21 | 83.07 (76.6–89.1) | 79.86 |
| mot_hop_d2 | router | 237,578 | 73 → 30 | 4.0 | 1, 2, 1 | 88.54 | 63.54 | 83.33 | 69.79 | 76.30 (72.7–82.0) | 73.96 |
| mot_hop_d3 | router | 221,038 | 78 → 30 | 3.3 | 1, 1, 1 | 94.79 | 65.62 | 85.42 | 76.04 | 80.47 (76.6–85.2) | 78.82 |
| mot_hop_chain_d2 | deepest | 241,039 | 89 → 30 | 3.0 | 2, 2, 2 | 91.67 | 67.71 | 89.58 | 77.08 | 81.51 (78.1–83.6) | 78.82 |
| mot_hop_chain_d3 | deepest | 228,609 | 82 → 30 | 3.3 | 3, 3, 3 | 94.79 | 62.50 | 93.75 | 79.17 | 82.55 (82.0–83.6) | 78.82 |
| mot_search1 | none | 168,482 | 50 → 30 | – | 0, 0, 0 | 93.75 | 64.58 | 93.75 | 76.04 | 82.03 (79.7–84.4) | 78.12 |

**Where the evidence came from, by hop depth:**

| Question | Arm | Runs | Pool per depth | Final sources per depth |
|---|---|---|---|---|
| NLP | router d1–d3 | all 9 | d0: 49, d1: 81 | d0: 3–4, d1: 14–18 |
| NLP | chain_d2 | r1, r2 | d0: 49, d1: 22, d2: 75 | d0: 3–4, d1: 2–3, d2: 22–23 |
| NLP | chain_d2 | r3 | d0: 49, d1: 22, d2: 17 | d0: 3, d1: 3, d2: 0 |
| NLP | chain_d3 | r1 | d0: 49, d1: 22, d2: 29, d3: 19 | d0: 3, d1: 3, d2: 0, d3: 2 |
| NLP | chain_d3 | r2, r3 | d0: 49, d1: 22, d2: 16, d3: 11 | d0: 3–4, d1: 4, deeper: 0 |
| OpenAlex | router d1–d3 | 8 of 9 | d0: 50, d1: 21–39 | d0: 24–28, d1: 2–6 |
| OpenAlex | router d2 | r2 | d0: 50, d1: 17, d2: 10 | d0: 26, d1: 4, d2: 0 |
| OpenAlex | chain_d2 | all 3 | d0: 50, d1: 18, d2: 16–32 | d0: 27, d1: 2, d2: 1 |
| OpenAlex | chain_d3 | all 3 | d0: 50, d1: 18, d2: 8, d3: 2–15 | d0: 26–27, d1: 2, d2: 1–2, d3: 0 |

**Where the tokens went.** Means per arm. Filter/rank is the stage that screens and ranks the
candidate pool. The four-search rows are single runs from earlier sweeps of the same questions
(`matched-300k-hop-nlp-v3`, `matched-600k-openalex-v1`):

| Question | Arm | Pool | Search stage | Filter/rank | Filter/rank per candidate | Total |
|---|---|---:|---:|---:|---:|---:|
| NLP | mot_search1 | 49 | 16.5k | 25.2k | 0.51k | 44.1k |
| NLP | router hop arms | 130 | 58–62k | 100–104k | 0.77–0.80k | 165–173k |
| NLP | mot_hop_chain_d2 | 127 | 64.9k | 106.2k | 0.84k | 179.0k |
| NLP | mot_hop_chain_d3 | 105 | 53.4k | 58.6k | 0.56k | 116.4k |
| NLP | deepscholar (four searches) | 117 | 60.9k | 65.4k | 0.56k | 131.1k |
| NLP | mot (four searches) | 147 | 79.4k | 73.8k | 0.50k | 156.6k |
| OpenAlex | mot_search1 | 50 | 20.0k | 136.8k | 2.74k | 168.5k |
| OpenAlex | hop arms (all five) | 73–89 | 45–52k | 161–180k | 1.98–2.47k | 221–241k |
| OpenAlex | deepscholar (four searches) | 111 | 80.5k | 223.4k | 2.01k | 316.7k |
| OpenAlex | mot (four searches) | 150 | 92.7k | 284.5k | 1.90k | 391.1k |
| OpenAlex | mot_no_specialization (four searches) | 139 | 83.0k | 363.8k | 2.62k | 459.6k |

### 10.3 Findings

1. **The forced chain makes depth a real variable. The router does not.**
   - The chain reached its depth limit in 12 of 12 runs (depth 2 six times, depth 3 six times).
   - The router went past depth 1 in 1 of the 12 runs that allowed it (OpenAlex `mot_hop_d2_r2`).
   - Adding the 12 runs counted in 9.4, the router has chosen a deeper seed in 3 of 24 runs
     that allowed one.
2. **Deeper links yield little evidence.** Reference lists two and three links from a search
   result are smaller, and the specialists keep few of their papers.
   - NLP: the depth-2 chain added 22–23 final sources at depth 2 in two runs and none in the
     third. The depth-3 chain ended with 7–8 final sources in total, 0–2 of them from depth 3.
   - OpenAlex: depths 2 and 3 together gave 1–2 of the 30 final sources in every chain run.
     Depth 3 gave none.
   - What a chain yields depends on the paper it commits to. Within each question, all six
     chain runs took the same first hop (a pool of 22 papers on NLP, 18 on OpenAlex) and
     diverged only after that.
3. **No arm's coverage stands out beyond replicate spread, the one-search control included.**
   - Four-judge means: 49.1–53.3 on NLP, with the control at 51.2; 76.3–83.1 on OpenAlex,
     with the control at 82.0.
   - The same arm's replicates span up to 16 points (NLP `mot_hop_chain_d3`, 42.9–58.9) and
     12.5 points (OpenAlex `mot_hop_d1`).
   - Maximum depth has no consistent direction on either question, whether comparing router
     d1, d2 and d3 or chain d2 and d3.
4. **The hop arms' lower cost on OpenAlex comes from smaller pools, not from cheaper papers.**
   - Per candidate, the hop arms filter and rank at the same rate as the four-search arms:
     about 2.0–2.5k tokens per paper against 1.9–2.6k.
   - They are cheaper because three hops add 23–39 papers with abstracts, where three more
     searches add 60–100. Their search stage is also smaller (45–52k against 80–93k).
   - Total tokens track pool size: r = 0.98 over the 18 NLP runs and 0.93 over all
     non-`simple` OpenAlex runs.
   - The one-search control matches the hop arms' coverage at 168k tokens on OpenAlex. That is
     72% of the hop arms' cost and 37–53% of the four-search arms'. On NLP it costs 44k, about
     a quarter of the hop arms.
   - On arXiv, hop-found papers cost more per candidate than search results (0.77–0.84k against
     0.50–0.56k), because more of them pass the filter and have to be ranked.
5. **The judges disagree on whether more evidence is better.**
   - On the NLP question, Selene's score falls as the final source count rises (r = −0.76
     over 18 runs). Qwen3-8B, Phi-4 and Mistral rise with it (r = 0.37–0.49). Pairwise
     correlations between judges range from −0.49 to 0.56.
   - With all four judges, the 15 NLP hop runs and the control are level: 52.3 against 51.2
     (exact one-sided permutation test, p = 0.38).
   - Without Selene, the hop runs average 8.6 points higher: 53.0 against 44.4, p = 0.034.
     This exclusion was decided after seeing the data, so treat that result as exploratory.
   - On OpenAlex every run ends with 30 final sources, and the split does not appear: 78.1
     against 78.1 without Selene.
6. **Rubric coverage does not check citations.**
   - Four of the 18 OpenAlex reports contain no source links at all, yet Qwen3-8B scored each
     of them 96.9%.
   - Two of them are router arms whose configuration has not changed since earlier sweeps. So
     this is variability in the synthesis stage, not an effect of the seed policy.

### 10.4 Interpretation

- **Depth.** With the forced chain, depth is now varied and measured. On both questions, going
  beyond one link adds few papers and no measurable coverage, because second- and third-degree
  reference lists are small and the specialists reject most of what is in them. For this
  harness and these two questions, the maximum hop depth does not matter.
- **Hops against a single search.**
  - Hops change the evidence base: on the NLP question, 15–18 of about 20 final sources were
    found by hopping.
  - The four-judge rubric mean does not register that change. Three of the four judges see a
    modest gain on the NLP question, and none see one on OpenAlex.
  - On OpenAlex, a single search with 30 final sources matches every other arm's coverage. It
    is the cheapest arm in this sweep; in the earlier sweep only single-shot `simple` (11k
    tokens) was cheaper.
- **Limits.** These are two questions with three replicates each. That is enough to show that
  depth beyond 1 adds little, but not enough for general claims about hops against searches.

### 10.5 Next steps

Section 11 runs steps 1–4.

1. **Measure grounding, not only rubric coverage.** Check whether each cited claim is supported
   by the cited source's abstract. Rubric coverage gave full marks to reports with no
   citations, and grounding is where hop-found evidence should show up if it helps at all.
2. **Run more questions rather than more replicates.**
   - Replicate standard deviation was 1–9 points per arm. The two questions differ by about 30.
   - A sweep of 8–10 arXiv-heavy questions × 2 replicates over three arms (router d1, chain d2,
     control) would test hops against a single search directly.
3. **Fix the judge panel before the next sweep.** Selene scores in the opposite direction on
   evidence volume. Decide whether it stays, and which aggregate is primary, before seeing
   results.
4. **Drop depth 3.** It never contributed a final source on OpenAlex and at most 2 on NLP.

### 10.6 Citation grounding (added 2026-11-23)

Rubric coverage does not check citations (finding 6), so both sweeps were also scored for
citation support.
- **Metrics.** DeepScholar-bench's Cite-P and claim coverage, with its own judge prompt
  ([`grounding.py`](../experiments/deepscholar_quality/grounding.py)). Claim coverage is the
  share of sentences of at least 50 characters that their citations support.
- **Judges.** Mistral-Small-24B and phi-4. Every reply parsed, and no citation link failed
  to match a final source.
- **Requests.** `cluster/requests/013` and `014` reran the sweeps; only the grounding step ran.

Means over three replicates:

| Arm | NLP: sentences cited | NLP: claim coverage, Mistral / phi-4 | OpenAlex: sentences cited | OpenAlex: claim coverage, Mistral / phi-4 |
|---|---:|---:|---:|---:|
| mot_hop_d1 | 28.6 | 14.75 / 17.53 | 25.0 | 11.45 / 14.95 |
| mot_hop_d2 | 21.5 | 13.51 / 16.18 | 45.7 | 18.80 / 23.73 |
| mot_hop_d3 | 26.9 | 11.00 / 15.00 | 23.3 | 12.67 / 10.92 |
| mot_hop_chain_d2 | 32.9 | 15.52 / 18.41 | 24.7 | 6.20 / 9.24 |
| mot_hop_chain_d3 | 16.7 | 13.91 / 15.30 | 21.2 | 18.02 / 18.02 |
| mot_search1 | 23.3 | 19.17 / 19.17 | 25.9 | 22.44 / 22.44 |

Findings:

1. **Most sentences cite nothing, so claim coverage is low everywhere.** 17–46% of sentences
   carry a citation, and 6–22% are supported. Cite-P equals claim coverage because each cited
   sentence carries exactly one citation.
2. **The one-search control has the highest claim coverage on both questions, with both
   judges.**
   - Control: 19.2 on NLP and 22.4 on OpenAlex.
   - Hop arms: 11.0–15.5 on NLP and 6.2–18.8 on OpenAlex.
   - The control also has the narrowest range across runs.
   - With three runs per arm on two questions, this is exploratory. The pre-registered
     8-question study tests it as comparison C2 on a primary metric.
3. **Unsupported citations mostly come from citing one source for several claims.**
   - In runs that cite each source once, 65 of 68 citations are supported (96%).
   - In runs that cite some source more than once, 61 of 148 are (41%).
4. **The two judges agree.** Over the 32 runs with any citation, claim coverage correlates
   r = 0.92 between Mistral-Small-24B and phi-4, with a mean absolute difference of 2.5 points.

## 11. Eight more questions: the pre-registered study (2026-11-23)

This section runs next steps 1–3 of section 10.5:
- grounding is measured;
- there are more questions instead of more replicates;
- the judge panel and the tests were fixed before any run.

Depth 3 is dropped (step 4). The design, questions, metrics and tests are in
[`hop-multiquestion-preregistration.md`](./hop-multiquestion-preregistration.md), committed
before the first run. Three amendments changed only how runs wait for arXiv; none changed what
a completed run produces. Generated tables:
[`sweeps/hopq-multiquestion.md`](./sweeps/hopq-multiquestion.md) for the analysis, and one
`sweeps/matched-300k-hopq-<question>-v1.md` per question with at least one completed run (six
of eight).

### 11.1 What ran

Eight questions × four arms × two replicates is 64 runs. Requests `024b`, `025`, `026b` and
`027`–`031` ran them. Completed runs per arm, and the cause where a cell failed:

| Question | `mot` | `mot_hop_d1` | `mot_hop_chain_d2` | `mot_search1` |
|---|---|---|---|---|
| sentiment-control | 2/2 | 2/2 | 2/2 | 2/2 |
| av-datasets | 0/2, relevance filter | 2/2 | 2/2 | 0/2, relevance filter |
| speech-coding | 2/2 | 2/2 | 2/2 | 2/2 |
| word2vec | 0/2, planner output truncated | 0/2, planner output truncated | 0/2, planner output truncated | 2/2 |
| radar-dnn | 2/2 | 2/2 | 2/2 | 2/2 |
| cantonese-asr | 0/2, invalid planner task | 0/2, relevance filter | 0/2, relevance filter | 0/2, invalid planner task |
| spp-cnn | 2/2 | 0/2, hop router output truncated | 2/2 | 2/2 |
| lowres-face | 0/2, relevance filter | 0/2, relevance filter | 0/2, relevance filter | 0/2, relevance filter |

[`experiments/deepscholar_quality/hopq_run_grid.py`](../experiments/deepscholar_quality/hopq_run_grid.py)
builds this grid from the results folders and, for the two questions with no completed run,
from the plan logs in `cluster/runs/029-*` and `031-*`.

- **28 of 64 runs failed, all inside the pipeline.** Each failure is one of three kinds:
  - **Runaway output.** Qwen3-8B keeps writing one free-text field (a task's `objective`) until
    it hits the 4,096-token output cap, so the JSON never closes. This happened in the round-1
    planner (word2vec) and in the hop router (spp-cnn).
  - **Invalid planner task.** The planner names a workflow that is not one of `broad`,
    `mechanism` and `contrast`, or leaves the objective empty. The response schema leaves
    `workflow` as a free string, so guided decoding does not prevent this (cantonese-asr).
  - **Nothing relevant found.** After all search rounds, DeepScholar's native relevance filter
    rejects every pooled paper, and the run stops (av-datasets, cantonese-asr, lowres-face).
    (Corrected after the diagnosis in section 12: an earlier version said this happened after
    round 1.)
- **Every failure repeated in the second replicate.** Both replicates of a failed cell failed
  the same way, and the truncated outputs broke off at the same character. At temperature 0,
  round 1 is effectively deterministic, so a second replicate is not a second chance.
- **Provider failures were absorbed.** One preflight failure on an arXiv timeout (spp-cnn,
  four searches, first replicate) was retried by the plan and completed. The arXiv health gate
  waited out four short refusals (2–6 minutes each) without using any run's attempt.
- **Retry wording.** The pre-registration says a run that "fails twice (the plan's single
  retry)" is excluded. The plan retries only provider refusals and runs that ended before
  generating. Pipeline errors are not retried, and given the previous point a retry would have
  repeated them. Every failed run above is excluded, as pre-registered.

Questions in each comparison, after exclusions:
- C1, hops instead of more searches (`mot_hop_d1 − mot`): sentiment-control, speech-coding,
  radar-dnn (3).
- C2, hops against a single search (`mot_hop_d1 − mot_search1`): the same 3.
- C3, forced chain against router hops (`mot_hop_chain_d2 − mot_hop_d1`): those 3 and
  av-datasets (4).

Router hops (`mot_hop_d1`) are in every comparison and failed on four of the eight questions,
which is why so few remain.

### 11.2 Pre-registered results

Per question, each arm's score is its mean over completed replicates. Mean paired difference
across questions; the interval is the pre-registered bootstrap; wins / losses count questions.

| Comparison | Questions | Rubric coverage, 4 judges | W / L | Claim coverage, Mistral | W / L |
|---|---:|---:|---:|---:|---:|
| C1 `mot_hop_d1 − mot` | 3 | −3.0 (−8.2 to 2.0) | 1 / 2 | +9.2 (4.2 to 18.9) | 3 / 0 |
| C2 `mot_hop_d1 − mot_search1` | 3 | −3.0 (−8.2 to −0.4) | 0 / 3 | −0.1 (−18.6 to 19.3) | 1 / 2 |
| C3 `mot_hop_chain_d2 − mot_hop_d1` | 4 | +0.2 (−1.1 to 1.7) | 2 / 2 | +0.8 (−11.5 to 13.0) | 3 / 1 |

- **No difference is detectable at this sample size.** All six Holm-adjusted p-values are
  1.00. With three questions the smallest possible exact p is 0.25, and with four 0.125, so no
  result could have passed the correction.
- **The intervals are not real 95% intervals.** Resampling three questions can only produce
  means between the smallest and largest difference, so each interval is close to the range of
  the observed differences. An interval that excludes zero here means only that every question
  went the same way.

Per-question means for the two primary metrics:

Rubric coverage (4-judge mean) / claim coverage (Mistral-Small-24B), means over completed
replicates; — means the arm has no completed run on that question.

| Question | `mot` | `mot_hop_d1` | `mot_hop_chain_d2` | `mot_search1` |
|---|---:|---:|---:|---:|
| sentiment-control | 32.4 / 9.8 | 34.4 / 28.7 | 32.8 / 12.9 | 34.8 / 9.4 |
| av-datasets | — | 60.2 / 0.0 | 59.8 / 17.3 | — |
| speech-coding | 59.0 / 11.6 | 50.8 / 16.0 | 53.1 / 17.4 | 59.0 / 34.6 |
| word2vec | — | — | — | 78.1 / 27.8 |
| radar-dnn | 60.9 / 10.0 | 58.2 / 14.2 | 58.6 / 14.4 | 58.6 / 15.2 |
| cantonese-asr | — | — | — | — |
| spp-cnn | 77.3 / 22.7 | — | 71.5 / 28.3 | 69.1 / 27.8 |
| lowres-face | — | — | — | — |

On av-datasets, neither router-hop report cited a source, so its claim coverage is 0 while its
rubric coverage is the higher of the two arms that completed (section 10.3, finding 6, again).

### 11.3 Findings

1. **The pre-registered study cannot answer its questions.** Pipeline failures left 3–4 paired
   questions per comparison, where the design assumed eight. The answer is "no detectable
   difference", and the data would have supported no other answer.
2. **Hops instead of more searches: higher claim coverage, slightly lower rubric coverage.**
   Router hops beat four searches on claim coverage on all three paired questions (+4.2 to
   +18.9 points), and lost on rubric coverage on two of three. Four searches had the lowest
   claim coverage of any completed arm on three of the four questions where it completed.
   Most of the gap is in how many sentences carry a citation at all: router-hop reports cited
   10.3 points more of their sentences (3 / 0, a secondary metric). Uncorrected, and three
   questions.
3. **Hops did not beat a single search on rubric coverage.** The one-search control matched or beat router hops
   on rubric coverage on all three paired questions (by 0.4–8.2 points). On claim coverage it
   was level on average, but question by question the gap swung between −19 and +19 points.
   It used 33k–99k fewer tokens per run. With section 10's two questions, router hops have not
   beaten one search by more than 1.5 points of rubric coverage on any of five questions.
4. **A forced depth-2 chain scores the same as router hops.** Rubric coverage was within 2.4
   points on all four paired questions, and the mean difference was +0.2. The chain cost 25k
   more tokens on average.
5. **The harness, not the hop policy, is now the main source of lost evidence.** 28 of 64
   runs failed, on five of eight questions, and failures repeat exactly across replicates.
   Every arm lost at least one question: router hops 4, four searches 4, forced chain
   3, one search 3. Which arm survives a question depends on small differences
   in the round-1 prompt: on av-datasets the hop arms completed and the others did not; on
   spp-cnn only router hops failed.

Exploratory, not pre-registered. Scoring failed runs as zero
([`sweeps/hopq-multiquestion.md`](./sweeps/hopq-multiquestion.md), second half) puts six
questions into every comparison. Router hops then trail one search by 16.0 points of rubric
coverage (1 win, 5 losses) and 9.3 points of claim coverage (1 / 4), mostly because router hops
failed where one search did not. Cantonese-asr and lowres-face, where every run failed, would
add a tie at zero to every comparison; they are left out because they have no results folder.

### 11.4 Next steps

The hop question is not worth more GPU time until the harness stops failing. In order:
1. **Make the response schemas strict.** Constrain `workflow` to the three names in both the
   planner (`Task`) and the hop router (`HopChoice`), and cap `objective` with a `maxLength`
   so guided decoding cannot run away. Both are small changes in `comparison.py`.
2. **Do not stop when the relevance filter rejects everything.** Section 12 explains why a
   broader search would not have helped, and what was done instead.
3. **Retry a schema failure with a different sample.** At temperature 0 a retry repeats the
   failure. A retry at a small positive temperature, or with a different seed, would not.
4. **Then rerun the same eight questions as a new pre-registered study.** The fixes change
   every arm, so these runs cannot be mixed with the ones above. Same arms, metrics and
   tests; about 16 hours on Bouchet.

## 12. Harness fixes (2026-11-30)

Section 11 lost 28 of 64 runs to the pipeline. This section diagnoses those failures from the
runs' own traces, fixes them, and checks the fixes on the cells that failed.

### 12.1 Diagnosis

Request `033b` ran [`scripts/plans/hopq_diagnose.sh`](../scripts/plans/hopq_diagnose.sh) on
Bouchet, with no GPU. For every failed run, and one completed run per question for contrast, it
read the model trace, the queries and the source pool. Output:
[`cluster/runs/033b-hopq-diagnose/plan.log`](../cluster/runs/033b-hopq-diagnose/plan.log).

- **Runaway objectives (word2vec, spp-cnn).**
  - The round-1 planner wrote one task objective of 21,332 characters (hop arms) or 23,518
    (four searches) and stopped at the 4,096-token output cap (`finish_reason: length`). The
    JSON never closed.
  - On spp-cnn the hop router did the same in its first hop.
  - Objectives in completed runs were mostly 100–250 characters. The longest was 1,203.
- **Invalid workflows (cantonese-asr).**
  - The planner named the workflows `data_preprocessing` and `tokenization_mechanism`.
  - The planner's schema, as sent to vLLM, left `workflow` a free string. The hop router's
    schema already restricted it to the three names, and the router never failed this way.
- **The relevance filter rejected whole pools (av-datasets, cantonese-asr, lowres-face).**
  - The pools held 50–137 papers. DeepScholar's filter asks Qwen3-8B, reasoning first, whether
    each abstract is "relevant to the specific interests in the user's query". It answered no
    for every paper.
  - It was not a parsing failure: LOTUS counts an unparseable answer as relevant.
  - The papers were related but not specific. On av-datasets, which asks about the datasets
    themselves (KITTI, nuScenes, Waymo), the search returned 3D-detection method papers. The
    forced chain ran the identical search and completed: its hops reached papers those methods
    cite, presumably including the dataset papers. On cantonese-asr the pool was general speech
    recognition. On lowres-face, four searches tried four different queries and every pool was
    rejected.
  - So the fix proposed in section 11.4, one broader search, would not have helped: broader
    queries fetch more general papers. And three of the four arms have no acquisition left by
    then; only one search does.

### 12.2 Fixes

All in [`comparison.py`](../experiments/deepscholar_baseline/comparison.py), with tests in
`tests/test_coordinator_retry.py` and `tests/test_filter_fallback.py`.

| Failure | Fix | Cost |
|---|---|---|
| Invalid workflow | `workflow` is an enum of `broad`, `mechanism`, `contrast` in the planner and hop-router schemas, so guided decoding cannot produce anything else | none |
| Runaway objective | Objectives have `maxLength` 1,500 (and `minLength` 1) in both schemas. An objective that fills the cap is treated as a runaway | none |
| Any malformed coordinator reply | Planner, query-writer and hop-router replies that are invalid JSON, break the schema, have an empty objective or fill the cap are retried with up to two sampled replies (temperature 0.7, top_p 0.8, seeds 1 and 2). A temperature-0 retry would repeat the reply. Seeds are fixed, so runs stay reproducible | one or two extra calls, only when a reply is malformed |
| Filter rejects the whole pool | Keep the papers the specialists selected, in the order selected, at most `final_sources` (30). Native DeepScholar has no specialists and still fails | none: no model call, no acquisition |

- **Recorded per run.** Every retry (step, attempts, reasons) and every filter fallback (kept of
  pool) is in the comparison audit. The sweep summary lists them in a "Harness events" table.
- **Why the specialists' selection.** It is the agent's own relevance judgment, made per search
  or hop with up to ten papers each, and it already shapes the background summary. Ranking the
  whole pool with DeepScholar's pairwise ranker instead would cost several hundred
  chain-of-thought comparisons, about the whole 300k budget.
- **What the fallback means for scores.** A fallback report is built on papers the filter judged
  not specific to the question, so it should score lower. An arm that cannot find specific
  evidence then shows up as a low score instead of a missing run.
- **Unchanged.** Prompts, budgets, acquisitions, the filter and the ranker.
- **But replies can change even without a retry.** The stricter schemas change what guided
  decoding allows, and that can change temperature-0 replies that were valid before. The smoke
  test shows it: spp-cnn's router run, which ran away in both replicates of section 11,
  completed with no retry at all. So runs at the fixed code cannot be pooled with section 11's
  runs. They need a new study.

### 12.3 Smoke test on the failed cells

Six cells that failed in both replicates of section 11 were frozen at the fixed code
(`releases/matched-300k-hopq-*-fix1-*`) and run once each, generation only (requests `034`–`038`,
`HOP_SWEEP_GENERATE_ONLY=1`). No judge ran, and only completion status, source and token
counts and harness events were looked at, not answers or scores.

| Question | Arm | Failure in section 11 | Now | Harness event | Final sources | Tokens |
|---|---|---|---|---|---:|---:|
| word2vec | `mot` | planner runaway | completed | planner objective filled the 1,500-character cap; first sampled retry valid | 15 | 179,671 |
| spp-cnn | `mot_hop_d1` | hop-router runaway | completed | none | 18 | 181,279 |
| cantonese-asr | `mot` | invalid workflow | completed | none | 1 | 135,497 |
| cantonese-asr | `mot_hop_d1` | filter rejected the pool | completed | filter fallback, kept 30 of 84 | 30 | 93,098 |
| lowres-face | `mot_search1` | filter rejected the pool | completed | filter fallback, kept 10 of 50 | 10 | 47,949 |
| av-datasets | `mot_search1` | filter rejected the pool | completed | filter fallback, kept 2 of 50 | 2 | 50,610 |

- **All six complete.** Each used its usual acquisitions (four, or one for one search).
- **vLLM enforces `maxLength`.** The word2vec planner ran away again, but decoding stopped its
  objective at exactly 1,500 characters, so the JSON stayed valid. The length-cap rule caught it,
  and one sampled retry gave a valid plan.
- **The filter fallback did most of the work.** Three of the six cells needed it. Some fallback
  reports rest on very few papers (2 on av-datasets), and cantonese-asr's four-search report
  rests on the single paper its filter passed. These runs will be scored, not lost, and should
  score low where the evidence is thin.

### 12.4 Next step: rerun the study at the fixed code

The fixes change replies across the board (12.2), so section 11's runs cannot be patched. The
next step is a new pre-registered study at the fixed code: the same eight questions, four arms,
two replicates, judges, metrics and tests. Additions to fix in advance:
- runs that used the filter fallback count as completed, and the primary analysis includes them;
- a sensitivity analysis excludes them;
- retry and fallback counts are reported per arm.

That is 64 runs plus judging, about 16–20 hours on Bouchet. The smoke test above exposed six
of its cells' completion status and source counts, but no answer or score; the new
pre-registration should say so.
