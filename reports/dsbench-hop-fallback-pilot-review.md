# Revised citation-hop pilot review

Bouchet job `35009190`; 12 paired attempts, 10 completed pairs. Both arms hit the same known filter-format errors on `q22` and `q30`. No reports were generated. This is a development pilot, not a held-out evaluation.

## What reached the writer's source list

These are counts of new final-action papers, relative to the shared first three searches. “Kept” means present after native filtering and ranking, not independently verified relevance.

| Case | Final search: added / kept | Hop with fallback: added / kept |
|---|---:|---:|
| q02 | 41 / 11 | 6 / 0 |
| q06 | 10 / 1 | 10 / 0 (fallback) |
| q19 | 40 / 2 | 8 / 4 |
| q26 | 12 / 3 | 8 / 1 |
| q27 | 42 / 5 | 8 / 4 |
| q33 | 10 / 5 | 8 / 4 |
| q40 | 30 / 1 | 30 / 0 (fallback) |
| q41 | 35 / 0 | 3 / 1 |
| q45 | 36 / 6 | 8 / 1 |
| q61 | 26 / 5 | 5 / 2 |
| **Total** | **282 / 39** | **94 / 17** |

The hop arm spent 2.54M reported model tokens on these 10 cases versus 2.98M for search (about 15% less). The cap was the same, but the acquisition output sizes differed by design. The hop had a higher retention fraction (18% vs. 14%), yet fewer additional papers reached the writer in 8 of 10 cases. In the two fallback cases, both arms retrieved the same final-search candidates but kept different papers. The pilot does not isolate the source of that downstream variation.

## Qualitative review

I read the surviving candidates' titles and abstracts without arm labels, compared them with nearby entries in the shared pool, then looked up arm membership. This is a single-pass review, not a complete, independently adjudicated count of distinct approaches. Examples:

- **q19, speech-driven facial animation:** The hop supplied *VisemeNet* and talking-face methods using disentangled representations. These are directly relevant. The shared pool already had work on audio-driven visemes and content-aware facial animation, so some of the gain was better sourcing for an existing topic rather than a new topic.
- **q27, table discovery:** The hop supplied papers on continual learning, including generic forgetting and image-classification work. Search supplied *Semantic Table Retrieval using Keyword and Table Queries* and a paper on synthetic data for table representations. The latter pair was closer to the target task.
- **q41, serverless cold starts:** The hop supplied *Serverless in the Wild*, which added a production workload study. Search did not contribute a new source that survived here. The shared pool already covered cold starts, so the added value was a different kind of evidence, not coverage of cold starts for the first time.

**Decision:** The revised tool did not clear the pilot's bar for proceeding to report generation. It sometimes found useful complementary papers, but the review did not show a consistent gain in distinct, directly relevant prior work that survived filtering. The empty-hop fallback did not protect against nonempty but off-topic hops. This does not establish that citation hops are ineffective generally; it argues against scaling this replacement policy as-is.
