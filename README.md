# Citation-Graph Search and Paper Grouping for Deep Research Agents

Code for the paper *Citation-Graph Search and Paper Grouping for Deep Research Agents Under a Fixed Token Budget*. Starting from `DeepScholar-base`, we evaluate inference-time changes to retrieval, evidence selection, and synthesis while holding the backbone model (`Qwen/Qwen3.5-122B-A10B`) and per-report token budget (`1M` tokens) fixed.

## Repository Layout

```text
experiments/deepscholar_baseline/  Controlled Qwen3.5 runtime, gateway, retrieval, and pipeline variants
experiments/deepscholar_quality/   DeepScholar-Bench and ResearchQA scoring utilities
mot/                               Shared policy, URL normalization, benchmarks, and Qwen3-8B citation harness
configs/deepscholar_baseline/      Model, budget, and pipeline configs
scripts/                           Benchmark prep, Slurm shard runners, batch judges, and stage gates
tests/                             Offline unit tests for core harness and policy components
```

## Paper Variants and Code Architecture Mapping

| Paper System | Architecture ID | Description |
|---|---|---|
| `Simple RAG` | `simple` | Single-round retrieval with direct synthesis (no filtering or grouping) |
| `DeepScholar-base` | `deepscholar` | Reference LOTUS pipeline with 2 keyword rounds and pairwise ranking |
| `Ours` | `facet_mot_v4` | Subtopic queries, 8-seed specificity co-citation hop, list-wise selection (if > 30), clean theme grouping |
| `w/ per-seed search` | `facet_mot_v2` | Per-seed citation hops (3 seeds) with clean theme grouping |
| `w/ per-seed, w/o grouping` | `facet_mot` | Subtopic queries, per-seed hops (2 seeds), list-wise selection, no theme grouping |
| `w/ per-paper notes` | `facet_mot_v3` | 8-seed co-citation hop with dense per-paper notes inside each theme |
| `w/ summary retained` | `facet_mot_v5` | Task-neutral theme grouping while keeping the accumulated running summary |
| `Ours` (`no grouping` diagnostic) | `facet_mot_v4_no_outline` | 8-seed co-citation hop and list-wise selection without paper grouping |

## Setup

Install dependencies and fetch upstream submodules (`third_party/`):

```bash
bash scripts/setup/fetch_third_party.sh
pip install -e ".[dev]"
cp .env.example .env   # add OPENALEX_API_KEY for OpenAlex-backed runs and citation-importance scoring
```

## Running Tests

All unit tests run offline with mocked HTTP backends (no GPU or API key required):

```bash
pytest experiments/deepscholar_baseline/tests experiments/deepscholar_quality tests -q
```

## Reproducing Experiments

1. **Prepare benchmark manifests** (DeepScholar-Bench 63 arXiv papers and the stratified 100-question ResearchQA test subset):

```bash
export DS_DATASET_DIR=third_party/deepscholar-bench/dataset
export DS_SCRATCH_ROOT=./data/qwen35-suite
python scripts/prepare_qwen35_benchmarks.py --root .
python scripts/prepare_qwen35_benchmarks.py --rqa-test-100-only --datasets-dir "$DS_SCRATCH_ROOT/datasets"
```

2. **Run a suite and local judges on Slurm** (`Qwen3.5-122B-A10B` generation, `Selene-1-Mini` and `Mistral-Small-24B` judges, and completion gate):

```bash
export DS_ROOT="$PWD"
export VLLM_BIN=/path/to/vllm/bin
export DS_QUALITY_DIR=/path/to/quality/matched-300k-v3
export DS_ENV_FILE="$PWD/.env"
python scripts/queue_baselines.py --release path/to/release.json
```

For DeepScholar-Bench, retrieval stays strictly arXiv-only and pre-cutoff (`guard` enforced in `experiments/deepscholar_baseline/retrieval.py`). For ResearchQA cross-domain runs, phases set `search_backend: openalex`.

3. **Citation search ablation (`Qwen3-8B`):**

Run configurations live in `mot/systems/harness.py` and `configs/systems/mot_qwen3*.yaml`, executed via `python -m mot.run` and `python -m mot.score`.
