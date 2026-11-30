# Project 1: Building a Better Deep Research System

## Project description

Build a deep research agent that searches for relevant sources, reads and compares evidence, and writes a substantive report with verifiable citations. The objective is to achieve strong performance on three benchmarks—**Research QA, DeepScholar-Bench, and DeepResearch Bench II**—improving on a reproducible baseline under a fixed inference budget.

The central research question is: **Which changes to retrieval, evidence selection, or synthesis most improve the completeness and reliability of a research report?**

You can build your own agent using backbone models comparable to those in published literature (e.g., DR. TULU or Tongyi Deep Research).

## Benchmarks and evaluation

| Benchmark | What it evaluates |
| --- | --- |
| **DeepScholar-Bench** | Scientific literature synthesis: generating related-work sections from research queries. |
| **DeepResearch Bench II** | Broader research reports evaluated with fine-grained rubrics derived from expert reports. |
| **Research QA** | Long-form responses to research queries. |

DeepScholar-Bench directly tests scientific synthesis. **DeepResearch Bench II** is recommended as the second benchmark because its expert-derived, content-specific rubrics provide a complementary test of research depth and analysis. Both provide public evaluation code. Automated judgments still require spot-checking.

Sources: DeepScholar-Bench paper, DeepResearch Bench II paper, and DeepResearch Bench II evaluation code.

## Starting point and required comparisons

Start with **DeepScholar-base**, the reference system released with DeepScholar-Bench. Run the existing pipeline before changing it, and adapt its input/output handling for DeepResearch Bench II. The repository includes generation and evaluation components.

### Required comparisons

Compare the improved system against:

1. **A simple retrieval-and-generation baseline:** retrieve a fixed number of sources and generate a report in one pass.
2. **DeepScholar-base:** the reference pipeline, using the same backbone model as your system.
3. **The proposed system:** include an ablation with its main component removed.

Use the same model, search access, output-length limits, and per-query resource budget for the main comparison. If the backbone model also changes, report that as a separate experiment.

Ensure the base model is comparable between systems. For example, it is not a fair comparison if your system uses Claude Fable 5.1 while DeepScholar-base uses Qwen3-8B.
