# DeepScholar-Bench evidence-flow audit

This is a retrospective development audit. It does not estimate performance on new papers. No reports or evaluator scores were changed.

## Two checks

**Reference flow across all 54 common scored papers.** For each paper, take the benchmark references with modern numeric arXiv IDs, strip version suffixes, and deduplicate within that paper. Intersect with the saved acquisition pool, writer source list, and linked arXiv citations in `intro.md`. Counts are paper–reference pairs, not the official reference-coverage score (which uses fuzzy title matching and averages over papers). Same-topic substitutes do not count.

| Arm | Eligible references | Retrieved | Selected | Cited |
|---|---:|---:|---:|---:|
| Native | 608 | 116 | 89 | 77 |
| Search + search | 608 | 113 | 84 | 67 |
| Search + hop | 608 | 147 | 98 | 84 |
| Search + read | 608 | 108 | 80 | 69 |

Retrieval missed 76–82% of the exact-ID targets. Selection and writing also lost references, but those losses were smaller in absolute count. Not all losses are mistakes: a different relevant source can cover the same idea. The check excludes failed/unparseable reports and does not establish idea recall.

**Manual idea traces.** From the common scored set, group by first arXiv category (`cs.AI`, `cs.CL`, `cs.CV`, `cs.LG`, and a residual group; only the latter three groups were populated). Select the two smallest SHA-256 hashes of `dsbench-stage-audit-v1:{row}` in each group. Within each row use the smallest hash of `dsbench-stage-audit-v1:{row}:{zero_based_nugget_index}` among vital nuggets, falling back to all nuggets if none are vital. Inspect the same idea across all four variants: the saved candidate titles and abstracts, selected evidence, report wording, and original related work where needed. These are exploratory traces, not a blinded annotation study. A negative finding means direct support wasn't identified in the saved material, not that it is absent from the literature.

| Row / nugget index | Idea | What the saved runs show |
|---|---|---|
| 13 / 3 | Contrastive learning for long-tailed recognition | Relevant methods reached the writer in all four runs, and all four reports explained them. A positive control for the trace. |
| 23 / 2 | Online calibration using natural-scene features | All four selected the online targetless radar–camera paper and discussed natural features. Adaptation to dynamic scenarios was less explicit than the core method. |
| 33 / 3 | Sequential rehearsal beats concurrent rehearsal for dissimilar tasks | The original related work and target abstract identify this as the *target paper's own result*. Generated reports discuss prior findings on task similarity and frame the comparison as an open question. Treat as a target-result label, not a missing prior-work source. |
| 34 / 4 | Align prediction and optimization objectives | All four selected and discussed end-to-end risk budgeting, including prior work combining prediction and allocation. The benchmark's phrasing uses similar acronyms for separate and joint methods; judge the concept, not the acronym. |
| 44 / 3 | HashGNN combines hashing and graph neural networks for recommendation | The exact method was not identified in any candidate pool. The benchmark bibliography gives no arXiv link for its cited paper. Some variants selected nearby work on binary graph recommendation, which is not evidence for HashGNN specifically. |
| 12 / 1 | Event downsampling reduces bandwidth, memory, and compute | Reports generally motivated data reduction, but the named event-downsampling references were not identified in the candidate pools. Retrieved evidence addressed event compression, rate control, or downsampling in other domains; that is partial or adjacent support, not the same as covering prior event-downsampling methods. |

The traces suggest three distinct explanations: prior-work evidence didn't show up, the system covered the idea at a coarser level, or the reference label concerned the target paper itself. This sample did not establish a recurring case of direct support repeatedly reaching the writer and being ignored.

## Proposed test

Use a **facet-based second search**, not a tool-specific rule: derive a few distinct literature facets from the target title and abstract (e.g., method, closest alternatives, application or setting), record which already have direct evidence, and spend the final search slot on a weakly supported facet. Compare against the ordinary second-search policy with a shared prefix, the same number of searches and token cap, and unchanged filtering, ranking, and writing. Log facet coverage at the candidate, selected-source, and report stages; do not expose reference titles, ideas, or the original related-work section at generation time.

Freeze the policy before evaluating fresh papers on the same task. Retain the existing rubric, but separately report coverage of independently annotated, evidence-backed **prior-work** ideas; separate target-paper self-descriptions and note ideas outside the retrieval corpus. Use reviewers blinded to variant on an audit subset, require a source passage for direct support, and keep claim support, citation relevance, and completion as guardrails. Treat results on the original 63 as development evidence only.
