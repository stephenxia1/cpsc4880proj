# Acquisition-only pilot: revised citation hop

**Question:** Does the revised tool add distinct, directly relevant prior work that survives DeepScholar's existing filter?

- Select a small, topic-diverse sample from DeepScholar-Bench before examining any pilot outputs. Use a fixed selection rule independent of previous score changes. Treat it as development data.
- For each paper, reuse the same saved first three searches and their background in both arms. The control uses the original final keyword search. The tool arm prompts for an undercovered area of *prior work*, not a match for the target paper's new contribution. It follows one seed's citations and returns only new papers that directly address that area. If it finds no qualifying paper, use the original final search.
- Keep Qwen3.5-122B, the cutoff, and the downstream filter fixed. Stop after filtering; don't write reports. Give both arms the same model-token ceiling and log actual tokens and provider requests, including both legs when fallback runs. A provider interruption is not an empty result: record it separately and don't count it as a loss.
- Blind the review to which arm found each candidate. Compare how many **distinct prior-work approaches absent from the shared pool** each arm adds, before and after the unchanged filter. Ask for a supporting passage from the title or abstract, and count redundant papers on the same approach once.
- Advance to report generation on fresh papers only if the revised arm covers more distinct relevant approaches after filtering, with gains visible on multiple papers rather than one outlier. Treat a tie or mixed result as insufficient to justify a full run.

Example: the shared searches find event-camera compression, but little on downsampling event streams. The revised hop looks for **earlier ways to downsample those streams**, not for the exact probability model introduced by the target paper. If its neighbors only discuss compression, use the ordinary final search. If it finds a paper on a distinct downsampling approach and the native filter keeps it, that counts as new coverage.
