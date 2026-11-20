# DeepScholar-base integration

**Implemented locally through offline end-to-end execution. Stop before live
inference on Bouchet.** Current verification/release state is in
`reports/deepscholar-baseline-integration/PHASE2_STATUS.md`.

The earlier scaffold-only state is preserved in `PHASE1.md`. Its gap list is
historical, not the current implementation status.

## Baseline identity

- Raw DeepScholar pin: `c95413b3b2f3255b461b90d0ce650f685ae2d1ff`, unmodified.
- LOTUS pin: `aa81339c813e828bc2e4f51d4209a853c81ce7a2`.
- Separately hashed `deepscholar-compat-v1` overlay fixes accumulation/read
  updates, recursive accumulation, model/key/output-limit forwarding and
  implicit stage-LM configuration. See `overlay.py`.
- One Qwen3-8B backbone for search, filtering, categorization and generation;
  thinking disabled consistently at the shared model gateway.
- Existing DeepScholar filtering, ranking, categorization, insights and
  synthesis operators still execute. No mixture-of-tools controller exists yet.
- Retrieval uses explicit guarded arXiv/Tavily adapters instead of unguarded
  LOTUS network helpers. This is a disclosed integration choice that must be
  shared by the proposed system and ablations.

This is **not** an unmodified reproduction of the raw pin or an exact
reproduction of the paper's published configuration.

## Dependencies and tests

Use Python 3.12. Separate platform locks prevent installation of unused CUDA
dependencies in the baseline runtime:

```bash
uv venv --python python3.12 .venv
uv pip sync --python .venv/bin/python \
  experiments/deepscholar_baseline/requirements-macos.lock
uv pip check --python .venv/bin/python
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q \
  -c experiments/deepscholar_baseline/pytest.ini \
  experiments/deepscholar_baseline/tests
```

On Linux x86-64, use `requirements-linux.lock`, which pins a CPU-only torch
wheel with an official-index hash. No weights, embeddings, or tokenizers are
downloaded by the runtime/tests. LOTUS's package dependencies include torch and
sentence-transformers, but inference remains on the external vLLM endpoint.

Offline end-to-end tests run **real DeepScholar + LOTUS operators + Agents SDK**
through a loopback HTTP gateway. Only external model/retrieval responses are
scripted. A tiny fixture tokenizer is used in tests, not for live execution.
External socket connections, HF downloads, tracing and telemetry are disabled.
The four raw-upstream regression tests remain strict expected failures.

## Shared budget

`budget.py` and `gateway.py` enforce one ledger across every stage, including
the search agent's direct SDK calls:

- A maximum number of physical model and retrieval attempts.
- A maximum sum of model prompt + completion tokens across the query.
- An explicit per-call output cap, no streaming or multiple completions.
- Backend model/context metadata must match the configured loopback vLLM server.
- Each dispatch reserves the **whole backend context allowance plus capped
  output**, then refunds to reported prompt/completion usage.
- Failed/missing/inconsistent usage is charged at the full reservation and
  latches a stop. SDK retries cannot obtain extra inference past that stop.

This conservative admission rule can leave budget unused because the next
request needs reservation headroom. Report actual usage, charged usage and
headroom failures separately. It is NOT an exact-tokenizer utilization policy.
The same admission rule must apply to the proposed system.

Resource snapshots are journaled and fsynced before physical dispatch, so an
interrupted job retains its reservations. Raw protocol traces are saved as
`model-trace.RESTRICTED.jsonl`; they are **not manually cleared for inspection**
merely because the question is non-biological.

## Retrieval and output policy

- Search results are screened for blocked URLs/titles before model exposure.
- DeepScholar-Bench is arXiv-only, strictly before its cutoff; unknown dates
  are rejected and query-paper exclusion metadata is required.
- Reads require an already admitted source. Every webpage redirect target is
  checked before fetching and the final title is checked before returning text.
- arXiv reads use the admitted abstract. The tool is an abstract reader,
  not a newly introduced PDF/full-text reader.
- Date-limited web reads are disabled until final-page dates can be verified.
- Web reads support HTML only. Private literal IPs are rejected; this is not
  a general untrusted-web sandbox or comprehensive DNS-rebinding defense.
- API attempt counts include retries and redirect hops.

`intro.md` is the native cited narrative; `report.md` also contains upstream
reference tables. A declared tokenizer-based narrative limit fails rather
than silently truncates an overlong report.

`exports.py` writes:

| Benchmark | Native export |
|---|---|
| DeepScholar | `deepscholar/input/<row>/{intro.md,paper.csv}` |
| ResearchQA | ID-matched `outputs.jsonl`, preserving native Markdown |
| DeepResearch Bench II | `drb2/report/deepscholar_base/idx-<idx>.md` |

The DeepScholar export is tested through the actual official parser using
fixture metadata. ResearchQA/DRB II exports are schema/file-contract tests;
their full judges have NOT been run. No gold/rubric dataset is read by generation.

## Citation-hop arm (`mot_hop`)

`mot_hop` is the MoT v3 coordinator with round 2's searches replaced by citation hops.
A hop follows the reference list of a paper a specialist selected and admits the arXiv
papers it cites. The papers selected from a hop can be followed in turn, up to a set
maximum hop depth. Filtering, ranking and synthesis are unchanged.

- **Round 1:** the router delegates `seed_searches` arXiv search tasks, exactly as in `mot`.
- **Round 2:** the router spends up to `hop_actions` hops. For each one, the router
  chooses a seed and a workflow. The seed must be a selected paper that hasn't been
  followed yet and whose depth is below `max_hop_depth`. The specialist then reads the
  cited papers exactly as it reads search results.
- **Depth:** search results are depth 0. A paper cited by a depth-d paper is depth d+1.
  A paper reached more than one way keeps its smallest depth. The phase stops early if
  no eligible seed remains.
- **Budget:** each search and each hop is one of the same four acquisition actions, so
  `seed_searches + hop_actions <= 4`. A hop goes at most one link deeper, so
  `max_hop_depth <= hop_actions`.
- **Data sources:** reference lists come from the Semantic Scholar graph
  (`api.semanticscholar.org`, keyed by `S2_API_KEY`, paced at one request per second).
  Each cited paper's title, abstract and date come from the arXiv API. Hop rows
  therefore pass the same blocked-source and date-cutoff admission as search rows.
- **Direction:** only backward references are followed, never forward citations, so a
  hop cannot reach a paper newer than its seed.
- **Cost:** a hop costs two physical requests (graph plus arXiv `id_list`), or one if
  every cited paper is already in the pool. A seed missing from the graph is an empty
  hop. A 401/403/429/5xx response from either provider stops the run, as for search.
- **Outputs:**
  - `profile-metrics.json`: per-hop audit (seed depth, results, selections) and a
    `hop_summary` (hops executed, deepest depth reached, pool papers per depth).
  - `stats.json`: `citation_hop.final_source_depth_counts`, how many final sources
    came from each depth after native filtering and ranking.
  - `citation-hops.RESTRICTED.json`: the seed-to-cited-papers chains.
- **Depth sweep:** `matched_mot_hop_d{1,2,3}.yaml` fix the budget at 1 search plus 3
  hops and differ only in `max_hop_depth`. `launch execute` refuses a `mot_hop` bundle
  unless `S2_API_KEY` is set or `DS_ALLOW_UNKEYED_S2=yes` explicitly accepts the shared
  unkeyed rate limit; `outcome.json` records which (`citation_graph_keyed`). Export it
  before `sbatch`, which passes the environment on.
- **Running the sweep on Bouchet:** `releases/matched-300k-hop-v1-*` freezes all seven
  arms at one commit: the four earlier arms plus depths 1–3, on the v3 development question.
  `scripts/plans/hop_sweep.sh` runs them through `driver.sbatch`:
  - One `deepscholar_comparison.sbatch` job per arm, retried once after a provider refusal.
  - One `deepscholar_quality.sbatch` job per local judge.
  - Then `experiments/deepscholar_quality/summarize_sweep.py`, which writes
    `results/retained-matched-300k-hop-v1/` and `reports/citation-hop-depth-sweep-results.md`.

  Rerunning the plan skips completed work. The plan's header has the exact command.

## Release and live boundary

`launch.py freeze/check` hashes runtime sources, dependency locks, the upstream
overlay, one approved existing request, scope provenance, and budgets. Existing
result/release directories are never overwritten or resumed.

The intended first live case is the **previously approved battery-engineering
ResearchQA development question**, not a fresh evaluation question. Its prior
inspection history is explicit. The agentic readiness profile returns up to
three results per query and selects up to three sources to keep the first
integration run bounded. It is arXiv-only and is NOT a general-domain quality
evaluation configuration.

- Ceiling: 262,144 total model tokens, 64 physical model attempts,
  12 retrieval/read attempts, 4,096 output tokens/call and narrative tokens.
- Slurm ceiling: one GPU, 30 minutes, no automatic requeue.
- Cached Qwen snapshot: `b968826d9c46dd6066d109eabc6255188de91218`.
- Cached tokenizer hash checked before inference.
- Existing vLLM 0.19.1 environment is read-only and separate from this runtime.

`scripts/slurm/deepscholar_offline_preflight.sbatch` only sets up this checkout's
own environment and runs fixture tests on CPU. The GPU readiness script requires
both explicit environment authorization and an opt-in live CLI argument. It has
not been submitted.

Live vLLM JSON/tool adherence, real retrieval availability, final support,
quality and latency remain unestablished. A successful local scripted run is
not evidence for those properties.
