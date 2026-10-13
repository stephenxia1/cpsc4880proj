"""Run one system on one benchmark: python -m mot.run --system configs/systems/X.yaml --benchmark B

Writes results/<run_id>/:
  outputs.jsonl  one row per query, in DR Tulu's generate-dataset format plus the source
                 registry (so citations can be rendered later) and run metadata
  traces.jsonl   one row per query: every tool call, specialist call and refusal, timed
  errors.jsonl   queries that raised; a rerun retries them
  run.json       config, benchmark, code and model versions

Reruns skip queries already in outputs.jsonl, so a job that hits its time limit can resume.
"""

from . import env  # noqa: F401  (must precede dr_agent imports)

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

import requests
import yaml

from . import benchmarks, costs, systems
from .context import QueryState, query_scope
from .toolkit import LEAF_TOOLS


def _jsonable(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return obj


def _trim_traces(traces: Any) -> Any:
    """Drop raw API payloads from leaf tool calls; the source registry keeps what we use.

    They are most of the bytes (full Serper and Semantic Scholar responses). Specialist
    calls keep theirs: it holds the specialist's report and evidence ids.
    """
    if isinstance(traces, dict):
        for call in traces.get("tool_calls") or []:
            if isinstance(call, dict) and call.get("tool_name") in LEAF_TOOLS:
                call["raw_output"] = None
    return traces


def _append(path: Path, row: Dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str, ensure_ascii=False) + "\n")


def _done_ids(path: Path) -> set:
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        return {json.loads(line)["example_id"] for line in f if line.strip()}


def _git(cwd: Path) -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _served_models() -> Dict[str, Any]:
    """What each running vLLM server reports (model id and the weights path it loaded)."""
    served = {}
    for alias in ("drtulu", "qwen3"):
        url = os.environ.get(f"MOT_{alias.upper()}_URL")
        if not url:
            continue
        try:
            served[alias] = {"url": url, "models": requests.get(f"{url}/models", timeout=5).json().get("data")}
        except Exception as e:
            served[alias] = {"url": url, "error": repr(e)}
    return served


def _model_revisions(config: Dict[str, Any]) -> Dict[str, Any]:
    """The Hugging Face snapshot (commit hash) of each local model the config uses.

    vLLM serves the repo id, so /v1/models does not say which revision was loaded; the
    local cache does, since the job serves whatever snapshot download_models.sh fetched.
    """
    from huggingface_hub import snapshot_download

    from .endpoints import resolve
    from .needs import aliases

    revisions = {}
    for alias in sorted(aliases(config)):
        repo = resolve(alias).model
        try:
            revisions[alias] = {"repo": repo, "snapshot": Path(snapshot_download(repo, local_files_only=True)).name}
        except Exception as e:
            revisions[alias] = {"repo": repo, "snapshot": None, "error": type(e).__name__}
    return revisions


def _manifest(args, config: Dict[str, Any], n_items: int) -> Dict[str, Any]:
    pins = env.THIRD_PARTY / "PINS"
    return {
        "run_id": args.run_id,
        "benchmark": args.benchmark,
        "system_file": str(args.system),
        "system": config,
        "replicate": args.replicate,
        "n_items": n_items,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "git_commit": _git(env.REPO_ROOT),
        "third_party": pins.read_text().strip().splitlines() if pins.exists() else None,
        "served_models": _served_models(),
        "model_revisions": _model_revisions(config),
        "mcp_cache_dir": os.environ.get("MCP_CACHE_DIR"),
    }


async def run(args) -> Path:
    with open(args.system, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    bench = benchmarks.get(args.benchmark)
    items = bench.load()
    if args.ids:
        wanted = set(Path(args.ids).read_text().split())
        items = [i for i in items if i.id in wanted]
    if args.limit:
        items = items[: args.limit]

    system_name = config.get("name") or Path(args.system).stem
    args.run_id = args.run_id or f"{bench.name}__{system_name}__r{args.replicate}"
    run_dir = Path(args.out) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    outputs, traces, errors = run_dir / "outputs.jsonl", run_dir / "traces.jsonl", run_dir / "errors.jsonl"

    manifest_path = run_dir / "run.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["system"] != config and not args.force:
            sys.exit(f"{run_dir} was started with a different system config; pass --force or a new --run-id")
    manifest = _manifest(args, config, len(items))
    with open(run_dir / "run_history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(manifest) + "\n")
    if not manifest_path.exists():
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    done = _done_ids(outputs)
    todo = [i for i in items if i.id not in done]
    print(f"[{args.run_id}] {len(done)} done, {len(todo)} to run", flush=True)
    if not todo:
        return run_dir

    system = systems.build(config, bench.tool_mode)
    semaphore = asyncio.Semaphore(args.concurrency)
    progress = {"ok": 0, "failed": 0}

    async def one(item) -> None:
        async with semaphore:
            state = QueryState(
                query_id=item.id,
                problem=item.problem,
                policy=item.policy,
                budget_total=getattr(system, "budget_total", None),
                budget_mode=getattr(system, "budget_mode", "shared"),
            )
            start = time.time()
            with query_scope(state):
                try:
                    # A query stuck on a hung request would otherwise hold its slot until
                    # the job's time limit.
                    result = await asyncio.wait_for(system(item.problem, item.dataset_name), timeout=args.query_timeout)
                except Exception as e:
                    progress["failed"] += 1
                    error = f"timed out after {args.query_timeout}s" if isinstance(e, asyncio.TimeoutError) else repr(e)
                    _append(errors, {"example_id": item.id, "error": error, "traceback": traceback.format_exc()})
                    _append(traces, {"example_id": item.id, "failed": True, "events": state.tracer.events})
                    return
            result = dict(result)
            row = {
                "example_id": item.id,
                "problem": item.problem,
                "final_response": result.pop("final_response"),
                "full_traces": _trim_traces(_jsonable(result.pop("full_traces"))),
                "additional_output_data": {k: _jsonable(v) for k, v in result.items()},
                "original_data": item.original,
                "sources": {
                    sid: {**s, "text": s["text"][:800]} for sid, s in state.sources.by_id.items()
                },
                "meta": {
                    "run_id": args.run_id,
                    "replicate": args.replicate,
                    "latency_s": round(time.time() - start, 2),
                    "tool_calls_used": state.tool_calls_used(),
                    "budget_total": state.budget_total,
                },
            }
            _append(outputs, row)
            _append(traces, {"example_id": item.id, "events": state.tracer.events})
            progress["ok"] += 1
            if (progress["ok"] + progress["failed"]) % 10 == 0:
                print(f"[{args.run_id}] {progress['ok']} ok, {progress['failed']} failed of {len(todo)}", flush=True)

    await asyncio.gather(*(one(i) for i in todo))
    print(f"[{args.run_id}] finished: {progress['ok']} ok, {progress['failed']} failed", flush=True)
    return run_dir


def main(argv: List[str] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", required=True, type=Path, help="configs/systems/<name>.yaml")
    p.add_argument("--benchmark", required=True, choices=benchmarks.NAMES)
    p.add_argument("--replicate", type=int, default=0, help="run index; sampling makes replicates differ")
    p.add_argument("--limit", type=int, help="only the first N items (smoke tests, dev slices)")
    p.add_argument("--ids", help="file of example ids to run (whitespace-separated)")
    p.add_argument("--concurrency", type=int, default=int(os.environ.get("MOT_CONCURRENCY", 16)))
    p.add_argument("--query-timeout", type=float, default=float(os.environ.get("MOT_QUERY_TIMEOUT", 3600)),
                   help="seconds before one query is abandoned (logged to errors.jsonl, retried on rerun)")
    p.add_argument("--out", default=os.environ.get("MOT_RESULTS_DIR", str(env.REPO_ROOT / "results")))
    p.add_argument("--run-id")
    p.add_argument("--force", action="store_true", help="continue a run whose config changed")
    args = p.parse_args(argv)
    costs.install()  # log every model call's size, so reports can put compute beside quality
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
