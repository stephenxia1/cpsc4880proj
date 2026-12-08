# Citation-Graph Search and Paper Grouping for Deep Research Agents

Source code for the CPSC 4880 project **Citation-Graph Search and Paper Grouping for Deep Research Agents Under a Fixed Token Budget**, by Perryn Chang, Humphrey Xu, and Stephen Xia.

We compare changes to literature retrieval, evidence selection, and report synthesis using the same Qwen3.5-122B-A10B model and a 1,000,000-token generation budget per report. Our final pipeline adds queries targeting uncovered subtopics, citation-graph search, list-wise paper selection, and thematic grouping to DeepScholar-base. We evaluate related-work generation on DeepScholar-Bench and question answering on ResearchQA. The repository also retains earlier Qwen3-8B/DR Tulu mixture-of-tools experiments.

**Start with the offline quick start below.** It exercises report I/O on a laptop. Actual research generation requires a local vLLM server, model weights, and internet access to literature providers. Full cluster reproduction additionally requires the experiment manifests and judge assets described below; these are not bundled with the source code.

## Contents

- [Offline quick start](#offline-quick-start)
- [Install the research runtime](#install-the-research-runtime)
- [Paper variants and settings](#paper-variants-and-settings)
- [Prepare datasets](#prepare-datasets)
- [Generate one report](#generate-one-report)
- [Outputs and evaluation](#outputs-and-evaluation)
- [Full Slurm suites](#full-slurm-suites)
- [Tests and development](#tests-and-development)
- [Troubleshooting](#troubleshooting)
- [Code map and upstream sources](#code-map-and-upstream-sources)

## Offline quick start

Use **Python 3.12**, Git, and a shell on Linux or macOS. This smoke test needs no GPU, model download, upstream checkout, or API key. The installation step downloads Python packages.

```bash
git clone --branch main https://github.com/stephenxia1/cpsc4880proj.git
cd cpsc4880proj
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"

python -m experiments.deepscholar_baseline.cli offline-smoke \
  --output results/offline-smoke
```

Expected output includes `"status": "completed"`, `"fixture_only": true`, `"new_inference": false`, and `"new_retrieval": false`. Open `results/offline-smoke/intro.md` for the fixture narrative and `outcome.json` for its status. This checks the adapter and artifact format; it does not run a model or measure research quality. Choose a new output directory when repeating it: existing outputs are deliberately preserved.

Run commands below **from the repository root**. `experiments/` and `scripts/` are source-tree modules; installing `mot` alone does not expose them from arbitrary directories.

## Install the research runtime

The final Qwen3.5 pipeline uses a different environment from the older `mot` harness. Installing only `.[dev]` is sufficient for the smoke test, but **not** for real generation or the complete test suite.

### Pinned dependencies and upstream code

In the Python 3.12 environment above, install the appropriate lock:

```bash
# Linux x86_64 (Python 3.12 CPU-only PyTorch wheel):
python -m pip install -r experiments/deepscholar_baseline/requirements-linux.lock

# OR Apple Silicon macOS:
# python -m pip install -r experiments/deepscholar_baseline/requirements-macos.lock

bash scripts/setup/fetch_third_party.sh

python - <<'PY'
from experiments.deepscholar_baseline.environment import lock_path, verify_environment
state = verify_environment(lock_path())
print("Runtime lock verified; LOTUS commit:", state["lotus_commit"])
PY
```

Generation checks Python 3.12, locked package versions, and the pinned LOTUS Git commit. The macOS lock targets Apple Silicon; Windows and other architectures do not have validated locks. Keep vLLM in a **separate GPU environment** so its PyTorch dependencies do not replace the CPU runtime's lock.

`fetch_third_party.sh` clones ordinary repositories into the ignored `third_party/` directory and checks out fixed commits; these are not Git submodules. It records the commits in `third_party/PINS`. Leave the fetched DeepScholar sources unmodified: the runtime applies its compatibility overlay in `.cache/deepscholar-overlays/` and verifies the original sources.

### Credentials and hardware

```bash
cp .env.example .env
# Edit .env to supply the credentials needed for your chosen workflow.
```

| Setting/resource | When it is needed |
| --- | --- |
| `OPENALEX_API_KEY` | Citation-graph/per-seed retrieval, ResearchQA OpenAlex search, and OpenAlex-backed document-importance scoring. |
| `HF_TOKEN` | Hugging Face assets requiring authentication or accepted model terms. |
| `OPENAI_API_KEY` | Optional hosted judges in the older harness. Local generation/judges use the placeholder key `local`. |
| `S2_API_KEY`, `SERPER_API_KEY`, `JINA_API_KEY` | Older `mot` configurations selecting these providers; not the final arXiv/OpenAlex pipeline. |
| Generation hardware | The project used four NVIDIA H200 GPUs per Qwen3.5-122B-A10B server, tensor parallelism 4, and bfloat16. |
| Judge/8B hardware | Project jobs used one NVIDIA RTX PRO 6000 Blackwell GPU per server. |

The paper's jobs ran on Yale's Bouchet cluster using Slurm and vLLM. Slurm files contain Yale-specific account, partition, and CUDA-module settings. A standalone run can use another Linux GPU host with enough memory and a compatible vLLM installation. Allow disk space for model weights, upstream datasets, caches, and run traces; none are included in Git.

## Paper variants and settings

| Paper label | `architecture` value | Implementation |
| --- | --- | --- |
| Simple RAG | `simple` | One retrieval round and direct synthesis. |
| DeepScholar-base | `deepscholar` | Two keyword rounds, relevance filtering, pairwise ranking, and synthesis with the running summary. |
| Ours | `facet_mot_v4` | Subtopic queries, eight-seed citation-graph search, list-wise selection, and thematic grouping. |
| With per-seed search | `facet_mot_v2` | Three citation-hop seeds and thematic grouping. |
| With per-seed search, without grouping | `facet_mot` | Two citation-hop seeds and list-wise selection, without thematic grouping. |
| With per-paper notes | `facet_mot_v3` | Citation-graph search and dense notes in 2–4 themes, at most 18 assigned papers, and target-comparison instructions. |
| With running summary retained | `facet_mot_v5` | Task-neutral grouping plus up to 3,500 characters of the running summary. |
| No-grouping diagnostic | `facet_mot_v4_no_outline` | v4 retrieval/selection without grouping. |

These are the implemented variants, including changes beyond their abbreviated table labels. In particular, the two per-seed variants use different seed counts.

Model/search defaults are in [`qwen35_deepscholar.yaml`](configs/deepscholar_baseline/qwen35_deepscholar.yaml). A suite's release manifest selects the architecture and budget; the standalone example below sets them explicitly.

| Setting | Final benchmark setting |
| --- | --- |
| Model | `Qwen/Qwen3.5-122B-A10B` |
| Model revision | `dc4d348443bc740c68e2d77492492c11606384d5` |
| Temperature / thinking | `0.0` / disabled by the gateway |
| Total generation tokens | `1_000_000` input + output tokens per report, across stages |
| Context / per-call output | `40_960` / `4_096` tokens |
| Synthesis reserve | `25_000` tokens |
| Keyword retrieval | Two rounds, two queries per round, up to 50 results per query |
| Selected papers | Up to 30; v4 skips ranking when the filtered set already fits |
| v4 citation graph | Eight BM25-selected seeds; up to 24 retrieved arXiv references in the DeepScholar setting |
| v4 grouping | Prompt requests 2–5 themes |

`matched_300k.yaml` and `MatchedLimits()` default to **300,000**, not the final benchmark's 1M budget. Set 1M explicitly to match the final study. Retrieval/grouping variants were selected through exploratory DeepScholar-Bench comparisons; development and final evaluation overlap on that benchmark. These inference scripts do not fine-tune model weights.

## Prepare datasets

We use [DeepScholar-Bench](https://github.com/guestrin-lab/deepscholar-bench) and [ResearchQA](https://huggingface.co/datasets/realliyifei/ResearchQA), with DR Tulu's [official ResearchQA subset IDs](https://huggingface.co/datasets/rl-research/researchqa_official_subset_ids).

- **DeepScholar-Bench:** 63 target papers. Generation receives the abstract and publication cutoff; retrieval excludes the target and allows only eligible arXiv sources. Ground-truth nugget files are realigned by paper ID for evaluation without changing their contents.
- **ResearchQA:** question text and rubrics are preserved. Builders expose 50 validation questions sampled with seed 0, the 776-question official test subset shuffled with seed 42, and a 100-question test sample stratified proportionally by `general_domain` with seed 42. Generation manifests contain questions and original IDs, not rubrics.

This example prepares manifests without cluster release metadata. It downloads the pinned ResearchQA validation/test data and official subset IDs, then writes to `results/datasets`. Run it once per destination.

```bash
python - <<'PY'
import json
import urllib.request
from pathlib import Path
from scripts.prepare_qwen35_benchmarks import (
    RQA_TEST_URL, RQA_SUBSET_URL,
    build_dsbench, build_rqa_dev, build_rqa_test_mini, build_rqa_test_100,
)
from experiments.deepscholar_quality.dsbench import ensure_fixed_nuggets

dest = Path("results/datasets")
evaluation = dest / "eval_only"
evaluation.mkdir(parents=True, exist_ok=False)
for url, name in ((RQA_TEST_URL, "test.json"),
                  (RQA_TEST_URL.rsplit("/", 1)[0] + "/valid.json", "valid.json"),
                  (RQA_SUBSET_URL, "researchqa_official_subset_ids.json")):
    with urllib.request.urlopen(url, timeout=120) as response:
        data = json.load(response)
    (evaluation / name).write_text(json.dumps(data), encoding="utf-8")
dataset = Path("third_party/deepscholar-bench/dataset")
test = evaluation / "test.json"
ids = evaluation / "researchqa_official_subset_ids.json"
manifests = {
    "dsbench_63.json": build_dsbench(dataset / "papers_with_related_works.csv"),
    "researchqa_dev_50.json": build_rqa_dev(evaluation / "valid.json"),
    "researchqa_test_mini_776.json": build_rqa_test_mini(test, ids),
    "researchqa_test_100.json": build_rqa_test_100(test, ids),
}
assert [len(v) for v in manifests.values()] == [63, 50, 776, 100]
for name, items in manifests.items():
    with (dest / name).open("x", encoding="utf-8") as stream:
        json.dump(items, stream, indent=2)
    print(name, len(items))
ensure_fixed_nuggets(dataset, evaluation / "dsbench_nuggets_fixed")
PY
```

The full `python -m scripts.prepare_qwen35_benchmarks --root ...` command also creates a **cluster release** and requires `releases/qwen35-pilot-v1-inputs/manifest.json`, which is not tracked. Use the example above for a fresh checkout. Retain manifests and source revisions with every experiment; newly prepared files alone do not establish an exact replay of the paper's saved runs.

## Generate one report

This standalone call uses the same budgeted runtime as the batch runner. It performs real retrieval and inference, writes a new run directory, and does not depend on cluster release manifests.

### Start the model server

On a Linux GPU host, use a separate vLLM environment. The existing setup script defaults to `vllm==0.19.1`; ensure the build supports Qwen3.5 and your CUDA/GPU configuration. For example:

```bash
python3.12 -m venv ../cpsc4880-vllm
../cpsc4880-vllm/bin/python -m pip install 'vllm==0.19.1'
```

Download the pinned model from the research runtime environment; this is a large download:

```bash
python - <<'PY'
from pathlib import Path
from huggingface_hub import snapshot_download
from dotenv import load_dotenv
load_dotenv(".env")
snapshot = snapshot_download(
    "Qwen/Qwen3.5-122B-A10B",
    revision="dc4d348443bc740c68e2d77492492c11606384d5",
)
Path("results").mkdir(exist_ok=True)
Path("results/qwen35-snapshot.txt").write_text(snapshot)
print(snapshot)
PY

export QWEN35_SNAPSHOT="$(cat results/qwen35-snapshot.txt)"
../cpsc4880-vllm/bin/vllm serve "$QWEN35_SNAPSHOT" \
  --served-model-name Qwen/Qwen3.5-122B-A10B \
  --host 127.0.0.1 --port 30002 \
  --tensor-parallel-size 4 --dtype bfloat16 --language-model-only \
  --max-model-len 40960 --max-num-seqs 16 --gpu-memory-utilization 0.85
```

Keep the server running. In a second shell on the **same host**, activate `.venv`, return to the repository root, and check readiness:

```bash
curl --fail http://127.0.0.1:30002/health
curl --fail http://127.0.0.1:30002/v1/models
```

The gateway requires loopback HTTP `/v1` advertising the exact model ID and `max_model_len: 40960`. It uses vLLM's `/tokenize` endpoint for accounting; a generic chat-only API is insufficient.

### Run one manifest item

```bash
export DS_SEARCH_BACKEND=arxiv
python - <<'PY'
import asyncio
import json
from dataclasses import replace
from pathlib import Path
import yaml
from dotenv import load_dotenv
from tokenizers import Tokenizer
from experiments.deepscholar_baseline.budget import MatchedLimits
from experiments.deepscholar_baseline.integration import Request, Settings
from experiments.deepscholar_baseline.runtime import run_guarded

load_dotenv(".env")
root = Path.cwd()
items = json.loads((root / "results/datasets/dsbench_63.json").read_text())
item = items[0]
architecture = "facet_mot_v4"
settings = Settings(**yaml.safe_load(
    (root / "configs/deepscholar_baseline/qwen35_deepscholar.yaml").read_text()
))
settings = replace(settings, architecture=architecture,
                   api_base="http://127.0.0.1:30002/v1")
snapshot = Path((root / "results/qwen35-snapshot.txt").read_text().strip())
output = root / "results/standalone-dsbench/runs" / architecture / item["case_id"]
result = asyncio.run(run_guarded(
    Request.from_dict(item["request"]), settings,
    MatchedLimits(total_model_tokens=1_000_000),
    root / "third_party/deepscholar-bench", root / ".cache/deepscholar-overlays",
    output, tokenizer=Tokenizer.from_file(str(snapshot / "tokenizer.json")),
    model_key="local",
))
print(json.dumps(result, indent=2))
raise SystemExit(0 if result["status"] == "completed" else 1)
PY
```

Read `results/standalone-dsbench/runs/facet_mot_v4/q00/intro.md`. For another variant, change `architecture` to an ID from the table. For another item, change its index. Run tasks sequentially in separate processes: upstream LOTUS configuration is process-global.

For ResearchQA, select `researchqa_dev_50.json` or `researchqa_test_100.json`, set `DS_SEARCH_BACKEND=openalex`, and choose a separate output root such as `results/standalone-researchqa`. Preserve `original_id` for rubric matching. DeepScholar-Bench rejects the OpenAlex keyword-search backend; its citation-graph metadata can still come from OpenAlex.

## Outputs and evaluation

Generation and judging are separate. A completed generation does not imply a successful evaluation.

| Per-run artifact | Contents |
| --- | --- |
| `outcome.json` | Completion/failure status, error, architecture, and enforced-policy flags. |
| `intro.md` | Native cited narrative for evaluation; present after successful generation. |
| `report.md`, `paper.csv`, `sources.json` | Full report and selected source metadata. |
| `request.json`, `runtime-settings.json` | Exact task, source exclusions, and inference configuration. |
| `resources.json`, `resource-journal.jsonl` | Shared token accounting, calls, reservations, and failures. |
| `retrieval-audit.json`, `profile-metrics.json` | Search/filter decisions and stage profiling. |
| `environment.json`, `upstream-overlay.json` | Package versions and upstream/overlay provenance. |
| `*.RESTRICTED.*` | Detailed prompts, responses, or retrieved source pools; ignored by Git. |

The offline smoke test writes only basic I/O artifacts. Full runtime artifacts come from real or scripted-provider runtime runs.

The final report uses **Selene-1-Mini-Llama-3.1-8B** and **Mistral-Small-24B-Instruct-2501** as local judges. Their pinned revisions are in [`phi4.py`](experiments/deepscholar_quality/phi4.py). These substitutions should not be presented as results from the benchmarks' original hosted judges.

| Evaluation | Entry point and outputs |
| --- | --- |
| DeepScholar-Bench | `python -m experiments.deepscholar_quality.dsbench score --help`; writes `summary.json`, per-metric cells, and `judge-validation.jsonl`. Pass `--arms` explicitly: historical defaults are not the final paper variants. |
| ResearchQA batch | `python -m scripts.score_researchqa_batch --help`; writes `summary.json` and `per_question.jsonl`. Requires a verified suite release, generation manifest, original rubric file, and local judge. |
| Native export | `experiments.deepscholar_baseline.exports.export(run, destination)` exports successful narratives without rerunning generation. |

For a standalone DeepScholar evaluator, add the evaluator extras after installing the generation lock:

```bash
python -m pip install 'nltk==3.9.1' 'retry==0.9.2'
python -m pip install --no-deps -e third_party/deepscholar-bench/eval/nuggetizer
python -m nltk.downloader -d results/nltk_data punkt_tab
```

After generation, stop its server to free GPU memory. Download the judge using the same `snapshot_download` pattern above and its revision from `phi4.py`. For Mistral, the model ID is `mistralai/Mistral-Small-24B-Instruct-2501` and revision is `9527884be6e5616bdd54de542f9ae13384489724`. Start the judge in one shell:

```bash
export DS_JUDGE_SNAPSHOT=/absolute/path/to/the/downloaded/judge/snapshot
../cpsc4880-vllm/bin/vllm serve "$DS_JUDGE_SNAPSHOT" \
  --served-model-name mistralai/Mistral-Small-24B-Instruct-2501 \
  --tokenizer-mode mistral --host 127.0.0.1 --port 30003 \
  --max-model-len 16384 --dtype bfloat16 --gpu-memory-utilization 0.85 \
  --structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}'
```

Once `/health` responds, score the single `q00` report from another shell on that host using the research environment:

```bash
export NLTK_DATA="$PWD/results/nltk_data"
export PYTHONPATH="$PWD/mot/scorer_shims:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m experiments.deepscholar_quality.dsbench score \
  --eval-repo third_party/deepscholar-bench \
  --dataset-dir third_party/deepscholar-bench/dataset \
  --output-root results/standalone-dsbench \
  --score-output results/standalone-dsbench/score-mistral \
  --backend http://127.0.0.1:30003/v1 \
  --model-name mistralai/Mistral-Small-24B-Instruct-2501 \
  --count 1 --arms facet_mot_v4
```

To score a different DeepScholar-Bench item, replace `--count 1` with `--rows N`, where `N` is its zero-based dataset row (for example, `--rows 5` for `q05`).

Document-importance scoring also needs OpenAlex access. For cluster scoring, [`score_baseline_judge.sbatch`](scripts/slurm/score_baseline_judge.sbatch) expects evaluator extras under `DS_QUALITY_DIR/dependencies`, NLTK data under `DS_QUALITY_DIR/nltk_data`, and a `<model-name-with-slashes-replaced-by-__>.model.json` file containing each judge's local `snapshot` path. Installing the generation lock does not create that cluster asset bundle.

Paper metrics are reference coverage, document importance, nugget coverage, organization preference, sentence-averaged citation precision, claim coverage, ResearchQA rubric coverage, and generation tokens. ResearchQA maps five rubric ratings to 0, 0.25, 0.5, 0.75, and 1 and reports the mean as a percentage. Citation precision is not a fraction pooled over all citations in the corpus.

Align comparisons by question ID and use the same completed-item subset. Keep failed generation/judging counts visible. Scorer summaries contain partial valid-score means and, in some cases, separate zero-for-failure means; neither automatically reproduces the paper's common-subset tables. The report also averages organization over five scoring runs. No checked-in one-command script rebuilds every final table and statistical test from raw results.

## Full Slurm suites

The batch workflow submits generation shards, two judges, and a completion gate for each phase. Hashes bind the code, model metadata, compiled kernel, and datasets to a release.

Before submitting, prepare:

1. The pinned generation snapshot and verified compiled-kernel record.
2. A release JSON matching [`prepare_qwen35_benchmarks.py`](scripts/prepare_qwen35_benchmarks.py): `model_snapshot`, `kernel_preflight`, `orchestration_sha256`, `artifact_sha256`, `limits`, `architecture`, `output_root`, and `phases`. Dataset paths are absolute; ResearchQA phases use `search_backend: openalex`. Each variant needs its own release/output root.
3. Judge snapshots and evaluator dependencies in `DS_QUALITY_DIR` as described above.
4. Site-compatible vLLM and Slurm settings. Generation scripts use `$DS_ROOT/.venv/bin/python`.

Original release JSON files, compiled kernels, weights, and raw run/score directories are not tracked. The preparation script imports model/kernel metadata from an earlier pilot manifest; it is not a fresh-clone setup wizard.

Once these prerequisites exist, submit from the repository root:

```bash
export DS_ROOT="$PWD"
export PYTHONPATH="$DS_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_BIN=/absolute/path/to/vllm-environment/bin
export DS_QUALITY_DIR=/absolute/path/to/prepared-judge-assets
export DS_ENV_FILE="$DS_ROOT/.env"
mkdir -p logs
python -m scripts.queue_baselines --release /absolute/path/to/release.json
```

The queue fills in per-job `DS_SUITE_*`, manifest, model-arm, and shard variables. It writes `submission.jsonl` and `all-job-ids.json` under the release's output root. Generation lives under `<phase>/runs/<architecture>/<case_id>/`; judges write `<phase>/score-llama/` and `score-mistral/`; the gate writes `stage-summary.json`.

The shard runner reuses completed cases and records recognized task/provider failures. It refuses partial directories and unknown failures. The queue is not idempotent and does not automatically resubmit failed jobs. Preserve failures and use a reviewed new release/output root for retries. Changed code/datasets require updated provenance, not removal of integrity checks.

## Tests and development

After installing the locked research runtime and fetching upstream repositories:

```bash
python -m pytest experiments/deepscholar_baseline/tests \
  experiments/deepscholar_quality -q
```

Tests use scripted model responses and HTTP fixtures, including the real upstream pipeline through the local gateway. They require no GPU or research API key; gateway tests bind loopback ports. Coverage includes budgets, source exclusions, citation hops, grouping, exports, dataset selection, and failure handling. Some tests require the fetched DeepScholar checkout and exact dependency lock even with mocked providers.

The older `mot` harness has separate dependencies. Its constraints were validated on Linux with Python 3.10. Install it in a **separate environment** with the pinned DR Tulu agent:

```bash
python3.10 -m venv ../cpsc4880-mot
../cpsc4880-mot/bin/python -m pip install \
  -c scripts/setup/mot-env.constraints.txt \
  -e third_party/dr-tulu/agent -e ".[dev]" python-docx
../cpsc4880-mot/bin/python -m pytest tests -q
```

Its CLIs are `python -m mot.run --help`, `python -m mot.score --help`, and `python -m mot.report --help`. Configs live in `configs/systems/`, prompts in `mot/prompts/`, and cluster launchers in `generate.sbatch` and `score_local_judge.sbatch`. This is separate from the final `facet_mot_v4` pipeline. A `mot_qwen3` config alone is not the exact pre-registered citation-search ablation: that experiment also needs its specific manifests and saved run configuration.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `No module named experiments` or `scripts` | Run from the root with `python -m ...`; add the repository to `PYTHONPATH` for direct script/Slurm invocations. |
| Missing `lotus`, `agents`, or another runtime dependency | Install the platform lock; `pip install -e .` only installs lightweight `mot` dependencies. |
| Python/version/LOTUS provenance error | Use Python 3.12 and the exact lock. Keep vLLM and the older harness in separate environments. |
| Missing/modified upstream or overlay | Fetch pinned repos and preserve their tracked files. Keep compatibility changes in the separate overlay. |
| Backend model/context error | Match `--served-model-name`, `--max-model-len 40960`, and `/v1`; verify `/v1/models` and `/tokenize`. |
| Missing pilot release manifest | Use the standalone dataset/run instructions, or supply the cluster's pilot metadata. |
| Existing output / partial run preserved | Choose a new run/score directory; inspect `outcome.json` before retrying. |
| Retrieval 429/5xx or provider unavailable | Check credentials/connectivity and the retrieval audit. Transport retries are bounded; failures remain visible. |
| Missing evaluator module or NLTK resource | Prepare evaluator dependencies and `punkt_tab`; the generation lock does not install the judge bundle. |
| Slurm/CUDA/cached-model error | Adapt Yale settings and stage model/kernel/judge assets; cluster scripts set Hugging Face offline mode. |

## Code map and upstream sources

| Path | Purpose |
| --- | --- |
| [`integration.py`](experiments/deepscholar_baseline/integration.py) | Task/settings schemas and report I/O. |
| [`runtime.py`](experiments/deepscholar_baseline/runtime.py), [`budget.py`](experiments/deepscholar_baseline/budget.py), [`gateway.py`](experiments/deepscholar_baseline/gateway.py) | Execution, shared accounting, and local model gateway. |
| [`facet_mot.py`](experiments/deepscholar_baseline/facet_mot.py), [`comparison.py`](experiments/deepscholar_baseline/comparison.py) | Variants, query/grouping prompts, and stage composition. |
| [`retrieval.py`](experiments/deepscholar_baseline/retrieval.py), [`shared_arxiv.py`](experiments/deepscholar_baseline/shared_arxiv.py) | arXiv/OpenAlex retrieval, graph expansion, caching, and pacing. |
| [`experiments/deepscholar_quality/`](experiments/deepscholar_quality/) | Exports, evaluation, and local-judge parsing. |
| [`configs/deepscholar_baseline/`](configs/deepscholar_baseline/) | Backbone, search, and budget settings. |
| [`scripts/`](scripts/) | Dataset builders, shards, suite orchestration, and judges. |
| [`mot/`](mot/) | Shared policy/benchmark utilities and older research-agent harness. |
| [`experiments/deepscholar_baseline/tests/`](experiments/deepscholar_baseline/tests/), [`tests/`](tests/) | Research-runtime and older-harness tests. |

Provenance is explicit in [`fetch_third_party.sh`](scripts/setup/fetch_third_party.sh) and the dependency locks:

| Upstream | Pinned commit |
| --- | --- |
| [DeepScholar-Bench / DeepScholar-base](https://github.com/guestrin-lab/deepscholar-bench) | `c95413b3b2f3255b461b90d0ce650f685ae2d1ff` |
| [LOTUS](https://github.com/lotus-data/lotus) | `aa81339c813e828bc2e4f51d4209a853c81ce7a2` |
| [DR Tulu](https://github.com/rlresearch/dr-tulu) | `9d7b0371c085e9311ddec483ed39768c0bd9fe99` |
| [ResearchQA repository](https://github.com/realliyifei/ResearchQA) | `747a9a1330f097a0e20672240cb47e3cf02500ae` |
| [DeepResearch-Bench-II](https://github.com/imlrz/DeepResearch-Bench-II), used by the older harness | `b38f360603db9531b102aef8c166cedb8509b6f6` |

ResearchQA test data and subset IDs are pinned separately in [`prepare_qwen35_benchmarks.py`](scripts/prepare_qwen35_benchmarks.py). Consult upstream projects for their papers, dataset terms, and licenses.
