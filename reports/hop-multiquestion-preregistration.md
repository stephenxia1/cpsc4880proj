# Multi-question citation-hop study: pre-registration

**Registered:** 2026-11-23, before any of its runs. This file, the frozen bundles
(`releases/matched-300k-hopq-*-v1-*`) and the analysis script
(`experiments/deepscholar_quality/aggregate_questions.py`) are committed together, before the
watcher requests are queued. Nothing below changes after results arrive. Any analysis not
listed here will be reported as exploratory.

## Why

Section 10 of [`citation-hop-depth-sweep.md`](./citation-hop-depth-sweep.md) found no arm
better than the others on two questions. Replicate spread was 1–9 points per arm. Two questions
cannot show whether hops help in general, and rubric coverage ignores whether citations
support the claims that cite them. This study adds questions and a citation-grounding metric.
It also fixes the judge panel and the tests in advance.

## Questions

1. **Hops instead of searches.** At the same four acquisitions, do citation hops (one search
   plus three router-chosen hops) score differently from four keyword searches?
2. **Hops against no second round.** Do hops score differently from a single search?
3. **Depth.** Does a forced depth-2 chain score differently from router-chosen hops?

## Questions sampled

- **Pool.** ResearchQA validation rows (pinned revision `87cdd81`) in AI, NLP, computer
  vision, signal processing, electrical engineering, computing systems and physics fields.
  - Excluded: the fixed 50-question `researchqa_dev` sample, the two questions already used,
    and rows from the neuron-ablation survey.
  - Only question text, field and row id were read. No rubric was read.
- **Probe.** For each of 19 plausible candidates, the probe searched OpenAlex with the question
  text, took the five most relevant works with at least 10 references, and measured the share of
  their references that have an arXiv version.
  - Anchors: the neuron-ablation question scores 0.346, the battery question 0.040.
  - The probe script, per-candidate results and case generator are in
    [`configs/deepscholar_baseline/cases/hopq-selection/`](../configs/deepscholar_baseline/cases/hopq-selection/).
  - Semantic Scholar and arXiv were rate-limiting the sandbox, so this replaces the earlier
    Semantic Scholar probe. The two probes rank the anchors the same way.
- **Selection.** The eight highest shares, all at least 0.20. Grad-CAM in medical image
  analysis (0.417) was excluded under the project's non-biological scope, so the ninth
  candidate replaced it.
- **Source papers.** Where the row id is a Semantic Scholar corpus id, the source survey is
  blocked by URL and title in every arm. Otherwise none is blocked, as for the battery question.

| Slug | ResearchQA row | Field | Probe share | Source blocked |
|---|---|---|---:|---|
| sentiment-control | 260063224-s10 | Natural Language Processing | 0.751 | yes |
| av-datasets | 174539435308835552-s2 | Computer Vision & Pattern Recognition | 0.653 | no |
| speech-coding | 174539435613603248-s12 | Signal Processing | 0.392 | no |
| word2vec | 258832362-s3 | Natural Language Processing | 0.329 | yes |
| radar-dnn | 174539435410621408-s12 | Electrical Engineering | 0.319 | no |
| cantonese-asr | 246017121-s16 | Natural Language Processing | 0.290 | yes |
| spp-cnn | 174539435613601007-s4 | Signal Processing | 0.266 | no |
| lowres-face | 174539435308831603-s18 | Computer Vision & Pattern Recognition | 0.231 | no |

## Arms

Shared settings, as in sections 9 and 10:
- arXiv corpus and a 300k-token ceiling;
- four acquisitions;
- Qwen3-8B at temperature 0;
- verified title fallback for hops;
- two replicates per arm and question (64 runs).

| Arm | Round 1 | Round 2 |
|---|---|---|
| `mot` | 2 searches | 2 searches |
| `mot_hop_d1` | 1 search | 3 router-chosen hops, depth ≤ 1 |
| `mot_hop_chain_d2` | 1 search | 3 forced-chain hops, depth ≤ 2 |
| `mot_search1` | 1 search | none |

## Metrics

- **Primary 1: rubric coverage, four-judge mean.**
  - The judges are Qwen3-8B, phi-4, Selene-1-Mini and Mistral-Small-24B, with the same
    protocol as before.
  - Selene stays in the panel. Its opposite direction on the NLP question (section 10.3) is
    a known property, not a reason to drop it after the fact.
- **Primary 2: claim coverage (DeepScholar-bench), judged by Mistral-Small-24B.**
  - This is the share of sentences of at least 50 characters that their citations support.
  - The judge is the largest model on the panel and a different family from the Qwen3
    generator.
- **Secondary (uncorrected):**
  - rubric coverage without Selene;
  - Cite-P (Mistral-Small-24B);
  - claim coverage judged by phi-4;
  - share of sentences with a citation;
  - final sources found by hopping;
  - total tokens.

## Analysis

- **Unit.** One question. An arm's score on a question is the mean over its completed
  replicates.
- **Comparisons.** Each is paired across questions:
  - C1: `mot_hop_d1 − mot`;
  - C2: `mot_hop_d1 − mot_search1`;
  - C3: `mot_hop_chain_d2 − mot_hop_d1`.
- **Test.**
  - Exact two-sided Wilcoxon signed-rank test, dropping zero differences.
  - Holm correction over the six primary tests (3 comparisons × 2 primary metrics), at
    α = 0.05.
  - A bootstrap 95% interval for the mean paired difference: questions resampled, 10,000
    draws, seed 0.
- **Power, stated plainly.** With eight questions, the smallest possible exact p is 0.0078.
  So only an effect in the same direction on all eight questions can survive Holm correction.
  A non-significant result will be reported as "no detectable difference at this sample
  size", with its interval, not as evidence of no effect.
- **Failures.**
  - A run that fails twice (the plan's single retry) is excluded.
  - A question missing an arm entirely is left out of the comparisons involving that arm.
  - All exclusions are reported.
- **Unchanged after results:** questions, arms, judges, metrics, aggregation and tests. Any
  other cut, such as by probe share, field or the NLP question from section 10, is exploratory.

## Amendment 1 (2026-11-23, before any study run completed)

- **What happened.** The first sweep (request 015) failed three runs on `Provider unavailable:
  arxiv (429)`. arXiv was rate-limiting Bouchet. The harness backed off on Semantic Scholar and
  OpenAlex 429s, but an arXiv 429 stopped the run at once.
- **The fix.**
  - An arXiv 429 now gets the same kind of bounded backoff: 15, 30, 60, 60 and 60 seconds,
    honouring `Retry-After` up to a minute. After that the run stops, as before.
  - Other provider errors still stop the run immediately.
- **Bundles.** The 32 bundles were re-frozen at that commit, so they pass `launch check`.
- **What did not change.** Questions, arms, judges, metrics and tests. No run of this study had
  produced an answer, so nothing was seen before the change.
- **Older sweeps.** Their bundles were frozen before this commit, so they no longer pass
  `launch check` at later commits. Those sweeps are complete and are not rerun.

## Amendment 2 (2026-11-23, after request 024's first failed run)

- **What happened.** With the 429 backoff in place, request 024's first run failed on
  `Provider unavailable: arxiv (ReadTimeout)`. The 30-second timeout had been retried only
  once.
- **The fix.** arXiv timeouts after that first paced retry now draw on the same bounded
  backoff as arXiv 429s, so the two together still wait about four minutes at most. Semantic
  Scholar timeouts are still retried once.
- **Bundles.** The 32 bundles were re-frozen again.
- **Mixed code in request 024.** It started on the amendment-1 code and finishes on it. Any of
  its runs that fail are rerun on this code by a later request.
  - The two versions differ only in how long a run waits for a provider before stopping. Nothing
    a completed run produces depends on that.
  - Which version each run used is recorded in its bundle digest.
- **What did not change.** Questions, arms, judges, metrics and tests.

## Amendment 3 (2026-11-23, operational)

- **What happened.** From about 01:15 to 06:12 UTC, arXiv's API answered searches with 429
  "Rate exceeded." This came from arXiv's backend, behind its Fastly cache: a capacity limit
  that arXiv staff describe as system-level, not tied to a client's pace. It reached Bouchet and
  outside networks alike.
  - Request 026's first run failed its preflight twice, each time after the full backoff, and
    request 026 was cancelled.
- **The fix.** The sweep plan now runs an arXiv health gate before each generation job. One
  uncached search on the CPU node checks arXiv. While arXiv refuses, the plan waits, checking
  every two minutes, with a budget of 240 minutes per request.
  - Refusals therefore no longer use up a run's attempts.
  - Runs that fail for other reasons are handled as before.
- **What did not change.** Bundles, questions, arms, judges, metrics and tests. The gate decides
  only when a run starts.
- **Requests.** Request 026's question continues as request 026b.
