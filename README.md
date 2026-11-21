# cpsc4880proj

Code for our CPSC 4880 project: reproduce published deep-research results with small models, then test a
mixture-of-tools harness (an orchestrator that delegates to tool-restricted specialists) against the
reproduced single-agent baseline. The plan lives in the "Deep Research Implementation Plan" doc.

Everything runs on Yale's Bouchet cluster: vLLM serves DR-Tulu-8B and Qwen3-8B on the `gpu_devel`
partition, and the official benchmark scorers run as CPU jobs.

## Layout

```
mot/                    the package
  run.py                run one system on one benchmark (resumable)        python -m mot.run
  score.py              official scorer for a finished run                 python -m mot.score
  report.py             one CSV row per run, with tool-call profiles       python -m mot.report
  mcp_server.py         DR Tulu's tool server with a non-expiring cache   python -m mot.mcp_server
  systems/single.py     single-agent baseline: DR Tulu's own agent, prompt and answer fallback
  systems/harness.py    mixture-of-tools harness: orchestrator, specialists, verifier
  prompts/mot_v1.yaml   harness prompts
  tools.py, toolkit.py  search and browse tools with per-query policy, budget, tracing
  policy.py             per-task blocked URLs and titles, arXiv date cutoff
  benchmarks/           ResearchQA, DeepScholar-Bench, DeepResearch Bench II adapters
configs/systems/        one YAML per system (drtulu, qwen3, mot_qwen3 = H1, ...)
scripts/setup/          one-time setup (pinned upstream code, conda envs, model downloads)
scripts/slurm/          generate.sbatch (GPU), score.sbatch (CPU), official DR Tulu reproduction
tests/                  run anywhere, no GPU or API keys needed
third_party/            upstream repos at pinned commits (gitignored; fetched by setup)
```

## One-time setup on Bouchet

```bash
ssh <course>_<netid>@bouchet.ycrc.yale.edu
git clone <this repo> cpsc4880proj && cd cpsc4880proj
cp .env.example .env && nano .env          # S2_API_KEY to generate; OPENAI_API_KEY to score
mkdir -p logs

# Where models, caches and results go (default ~/project/cpsc4880). Course accounts have
# ~/project_cpsc4880/<account>/ instead. Use project space, not scratch (purged after 30 days).
echo 'export MOT_DATA=$HOME/project_cpsc4880/cpsc4880_<netid>/cpsc4880' > scripts/local.sh

salloc --partition=day --cpus-per-task=8 --mem=32G --time=3:00:00
bash scripts/setup/create_envs.sh          # third_party/ + conda envs mot, mot-vllm, mot-deepscholar
bash scripts/setup/download_models.sh      # DR-Tulu-8B, Qwen3-8B, benchmark data
curl -sI https://api.semanticscholar.org | head -1   # the tools need outbound internet
exit
```

`create_envs.sh` installs vLLM 0.19.1 from pip. If that fails, build it from source with
[YCRC's recipe](https://docs.ycrc.yale.edu/ai/pythonpackages/) into the `mot-vllm` env.
The `mot` env is installed against `scripts/setup/mot-env.constraints.txt`, the exact versions the
tests pass with on Linux. It holds crawl4ai at 0.7.8: newer releases pull in a litellm fork that
overwrites litellm's own files and breaks imports.

## Running

GPU jobs run on `gpu_devel`, which allows course accounts one job, two GPUs and six hours at a time
(`education_gpu` allows only one GPU). Each job serves one model
per GPU and runs a list of `system:benchmark:replicate` runs. Runs resume where they stopped, so
resubmitting the same `RUNS` continues a run that hit the time limit.

```bash
# Smoke test first: 3 queries, kept apart from real runs by the suffix
RUNS="drtulu:researchqa:0" LIMIT=3 RUN_SUFFIX=_smoke sbatch scripts/slurm/generate.sbatch

# Phase 1: DR-Tulu-8B and the untrained Qwen3-8B baseline, three replicates on ResearchQA
RUNS="drtulu:researchqa:0 qwen3:researchqa:0" PARALLEL=1 sbatch scripts/slurm/generate.sbatch
RUNS="drtulu:deepscholar:0 drtulu:drb2:0" sbatch scripts/slurm/generate.sbatch

# The reference: DR Tulu's own CLI and tool server on ResearchQA, untouched. It writes a normal
# run directory (researchqa__drtulu_official_s2-only__r0), scored and reported like ours.
sbatch scripts/slurm/repro_researchqa_official.sbatch

# Phase 2 prompt tuning: 50 validation-split queries, disjoint from the eval set
RUNS="mot_qwen3:researchqa_dev:0" sbatch scripts/slurm/generate.sbatch

# Phase 2: the harness (H1 vs qwen3, H2 vs drtulu, H3 without the verifier)
RUNS="mot_qwen3:researchqa:0 mot_qwen3_noverify:researchqa:0" PARALLEL=1 sbatch scripts/slurm/generate.sbatch
RUNS="mot_drtulu_specialists:researchqa:0" sbatch scripts/slurm/generate.sbatch

# Score (CPU job; judges are API calls), then look at the table
RUN_IDS="researchqa__drtulu__r0 researchqa__qwen3__r0" sbatch scripts/slurm/score.sbatch
column -s, -t < $MOT_DATA/results/summary.csv | less -S
```

`score.sbatch` also writes `summary_by_system.csv`, which averages replicates (mean and sd), the
form the plan's reproduction check uses. Runs with a `RUN_SUFFIX` stay out of the averages.

Watch a job with `tail -f logs/mot-gen-<jobid>.out`; server logs are in `logs/job-<jobid>/`.
A query that runs longer than `MOT_QUERY_TIMEOUT` (default 3600 s) is abandoned, logged to
`errors.jsonl`, and retried when the run is resubmitted.
YCRC cancels GPU jobs that keep the GPU under 10% busy, so keep `CONCURRENCY` (default 16) high and
score in CPU jobs. Jobs run on the 48 GB A40 or 32 GB RTX 5000 Ada nodes; for more KV-cache room ask for the A40s:
`sbatch --constraint=gpu:a40 ...`.

### Running plans without logging in (the watcher)

A session that can't reach Bouchet (a cloud Claude session, say) can still run plans through
`scripts/slurm/watcher.sbatch`, a small CPU job that polls this checkout's branch.

- **Request:** commit `cluster/requests/<id>.env` with `PLAN=scripts/plans/<plan>.sh` and,
  optionally, `HOP_SWEEP_*` / `DS_*` settings. The watcher runs it exactly as `driver.sbatch`
  would.
- **Results:** when the plan finishes, the watcher commits `results/`, `reports/` and
  `cluster/runs/<id>/` (`result.json`, `plan.log`) and pushes them.
- **Live status:** while a plan runs, `status.json`, `log-tail.txt` and `squeue.txt` are on
  the branch `watcher-status`.
- **Control:** push `cluster/cancel/<id>` to stop a request, or `cluster/STOP` to end the
  watcher.
- **Safety:** the watcher waits while a hand-submitted `mot-driver` is queued, and resubmits
  itself before the 24-hour limit.
- **Trust:** anyone who can push to the branch can start jobs under the watcher's account.

One-time setup, from the checkout:

```bash
git config --global credential.helper store && git pull   # enter a token scoped to this repo
mkdir -p logs && sbatch scripts/slurm/watcher.sbatch
```

## Outputs

Each run writes `$MOT_DATA/results/<benchmark>__<system>__r<replicate>/`:

| File | Contents |
| --- | --- |
| `outputs.jsonl` | One row per query in DR Tulu's format (`example_id`, `final_response` with `<cite id>` tags, `full_traces`), plus every source shown to an agent and run metadata |
| `traces.jsonl` | Every tool call (tool, query, latency, results, policy removals, budget), every specialist call (tokens, evidence count) and every refusal |
| `errors.jsonl` | Queries that raised; rerunning retries them |
| `run.json` | System config, git commit, upstream pins, the models vLLM served |
| `scores/` | The official scorer's raw output and `summary.json` |

The trace format is what the deferred Phase 3 ablations need: `python -m mot.report` already
prints mean tool calls per query split by tool, refusals, page-reader failures (`browse_failed`),
and citation health: cites per answer and `cited_ids_valid`, the share of cited ids that resolve to
a source an agent actually saw. Invalid ids are dropped from every benchmark export, so a low value
costs score before any judge runs.

## Choices that affect the numbers

- **Free tools instead of the paper's.** We have no paid search, so every config uses Semantic Scholar
  for both search tools (`search_tool_name: s2-only`, free key) and crawl4ai, a local headless browser,
  to read pages (`browse_tool_name: crawl4ai`, what DR Tulu was trained with). The paper's evaluation
  used Serper for web search and Jina for pages (`s2` and `jina`); with those keys, switch back in the
  config, or set `SEARCH_TOOL_NAME`/`BROWSE_TOOL_NAME` for the official reproduction script. Our
  DR-Tulu-8B numbers are therefore "same model, different search backend" relative to the paper's 75.7.
- **Concurrency limit.** dr_agent puts every model call behind one 20-slot semaphore. Inner calls
  (the page reader, our specialists) then wait behind outer ones and time out after 60 s. We lift the
  limit (`mot/env.py`); the official reproduction script keeps the upstream default, so comparing the
  two shows whether it matters.
- **Tool server.** Upstream's MCP server runs one tool call at a time (FastMCP calls sync tools on its
  event loop), so a slow page fetch stalls every concurrent query. `mot/mcp_server.py` runs tools in a
  thread pool, spaces Semantic Scholar calls to its rate limit, and never caches its error responses.
- **Tool errors.** A failed tool call (a Jina fetch error, a Semantic Scholar 429) is retried by
  dr_agent's MCP client (3 tries, with backoff) and then comes back to the agent as an error message.
  Upstream lets the final exception end the query (in its batch runner, a batch of 20).
- **Semantic Scholar rate.** The tool server spaces snippet searches `S2_MIN_INTERVAL_S` apart
  (default 1.0 s, the standard per-key limit). It is shared by every run in a job; lower it if your
  key allows more.
- **Page reader.** Upstream gives the reader 60 s per page and lets Qwen3 think first; past the
  limit the agent silently gets no page (`browse_failed` in the report). `tools.browse_agent_timeout`
  and `tools.browse_agent_thinking: false` change both, at the cost of matching the paper's setup.
- **ResearchQA scoring.** We call DR Tulu's own rubric-judging functions with its settings, but judge
  answers in parallel (`MOT_SCORE_WORKERS`, default 8). Upstream averages only the answers it
  managed to judge; `n_scored` in the report says how many that was.
- **Page-reader question.** Upstream stores the question on a shared object, so concurrent queries can
  clean pages against each other's questions. Ours reads it from the current query.
- **Cache.** API responses are cached forever (`$MOT_DATA/cache`), so reruns replay the same search
  results. Delete the cache to resample the live web.
- **DeepScholar-Bench.** Search is arXiv-only with the paper's date cutoff, as in the benchmark paper;
  the web specialist is off there. The task text drops the hand-written reference-list format
  because our systems cite with tags that the export turns into the links the scorer reads. 20 of 63
  ground-truth nugget folders in the release point at the wrong paper; we rebuild them by `qid`.
  Papers the scorer skips (no arXiv citations) count as 0, and relevance is rescaled to the paper's 0–1.
  Known scorer quirk, left as is because it hits every system alike: document importance strips
  punctuation from cited titles before matching them against OpenAlex with a 0.8 word-overlap
  threshold, so citations whose titles have hyphens or colons often find no match ("AI-Driven" becomes
  "aidriven"), and a paper with no matched citation scores 0.
- **DeepResearch Bench II.** The prompt is passed verbatim. Each task's source article is blocked in the
  tools (URLs and title), not only in the prompt, along with the benchmark's own pages. The judge is the
  repo's current GPT-5.5; the paper's Gemini-2.5-Pro is closed to new users, so re-score any baseline we
  compare against. DR Tulu gets the same short-form instructions it used on the original DeepResearch Bench.

## Developing without a GPU

```bash
pip install -e third_party/dr-tulu/agent && pip install -e ".[dev]"
pytest                      # scripted fake model and canned tool results
python -m mot.mcp_server --port 8000 &
python -m mot.run --system configs/systems/mot_debug_openai.yaml --benchmark researchqa --limit 2 --run-id debug
```

The `debug_openai` configs use an OpenAI model in every role; their numbers mean nothing.
