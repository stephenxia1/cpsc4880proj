"""Freeze/check a one-case development release; live execution is opt-in only."""

import argparse
import asyncio
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path

import yaml

from .budget import Limits, ObservationLimits, MatchedLimits, GuardError
from .integration import Request, Settings, _write_json
from .overlay import materialize

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_manifest(root=ROOT):
    files = sorted((root / "experiments/deepscholar_baseline").rglob("*.py"))
    files += [
        root / "experiments/deepscholar_baseline/requirements-linux.lock",
        root / "experiments/deepscholar_baseline/requirements-macos.lock",
        root / "scripts/slurm/deepscholar_readiness.sbatch",
        root / "scripts/slurm/deepscholar_offline_preflight.sbatch",
        root / "scripts/slurm/deepscholar_fix_preflight.sbatch",
        root / "scripts/slurm/deepscholar_profile.sbatch",
        root / "scripts/slurm/deepscholar_comparison.sbatch",
    ]
    files += [root / name for name in (
        "mot/__init__.py", "mot/policy.py", "mot/citations.py", "mot/env.py",
        "mot/benchmarks/__init__.py", "mot/benchmarks/base.py", "mot/benchmarks/drb2.py",
    )]
    return {str(path.relative_to(root)): sha(path) for path in files}


def load_limits(path):
    values = yaml.safe_load(path.read_text())
    cls = (MatchedLimits if "synthesis_reserve_tokens" in values else
           ObservationLimits if values.get("total_model_tokens", 0) is None else Limits)
    return cls(**values)


def freeze(request_file, scope_file, config_file, limits_file, destination, probe_query=None):
    request = Request.from_dict(json.loads(request_file.read_text()))
    scope = json.loads(scope_file.read_text())
    if (scope.get("scope") != "approved_nonbiological_development"
            or scope.get("request_sha256") != sha(request_file)
            or not scope.get("existing_dataset_provenance")
            or not scope.get("approval_reference")):
        raise GuardError("An explicit, hash-matched existing-question scope release is required")
    settings = Settings(**yaml.safe_load(config_file.read_text()))
    limits = load_limits(limits_file)
    if isinstance(limits, (ObservationLimits, MatchedLimits)):
        if (settings.search_mode, settings.search_steps, settings.queries_per_step,
            settings.results_per_query, settings.final_sources,
            settings.categorize_references, settings.generate_insights) != (
                "recursive", 2, 2, 50, 30, False, False):
            raise GuardError("This profiling entry point requires the declared paper pipeline settings")
        expected_report_limit = 4096 if isinstance(limits, MatchedLimits) else None
        if settings.generate_category_summary or settings.max_report_tokens != expected_report_limit:
            raise GuardError("Comparison/profile uses only native paper synthesis output")
        if isinstance(limits, MatchedLimits) and limits != MatchedLimits():
            raise GuardError("Frozen comparison requires the agreed 300k token configuration")
        if isinstance(limits, ObservationLimits) and settings.architecture != "deepscholar":
            raise GuardError("Uncapped profiling is only approved for DeepScholar")
    from .runtime import validate_request
    validate_request(request, settings)
    if settings.max_context_tokens != limits.context_tokens or settings.max_tokens_per_call != limits.output_tokens:
        raise GuardError("Model and resource limits differ")
    if probe_query is not None:
        probe = json.loads(probe_query.read_text())
        if (probe.get("source_example_id") != request.example_id
                or not isinstance(probe.get("query"), str) or not probe["query"]
                or probe.get("query_sha256") != hashlib.sha256(probe["query"].encode()).hexdigest()):
            raise GuardError("Provider probe must be hash-bound to this approved case")
    _, overlay = materialize(ROOT / "third_party/deepscholar-bench", ROOT / ".cache/deepscholar-overlays")
    destination.mkdir(parents=True, exist_ok=False)
    inputs = [
        ("request.json", request_file), ("scope.json", scope_file),
        ("config.yaml", config_file), ("limits.yaml", limits_file),
    ]
    if probe_query is not None:
        inputs.append(("probe-query.json", probe_query))
    for name, path in inputs:
        (destination / name).write_bytes(path.read_bytes())
    _write_json(destination / "freeze.json", {
        "code_sha256": code_manifest(),
        "release_sha256": {name: sha(destination / name) for name, _ in inputs},
        "overlay": overlay, "purpose": (
            "single-case paper-pipeline resource profiling with Qwen3-8B; not published benchmark reproduction"
            if isinstance(limits, ObservationLimits)
            else "matched-budget single-case architecture development; not quality evaluation"
            if isinstance(limits, MatchedLimits)
            else "single-case development readiness; not quality evaluation"
        ),
        "inference_launched": False,
        "comparison_contract": ({
            "architecture": settings.architecture,
            "shared_total_model_tokens": limits.total_model_tokens,
            "synthesis_reserve_tokens": limits.synthesis_reserve_tokens,
            "soft_planning_targets": {"search": 120000, "filter_rank": 155000,
                                      "synthesis_and_contingency": 25000},
            "acquisition_queries_max": 4,
            "results_per_query_max": 50,
            "final_sources_max": 30,
            "final_narrative_tokens_max": settings.max_report_tokens,
            "preflight_and_transport_retries": "separately audited physical attempts",
            "retrieval_transport": {
                "arxiv_shared_interval_seconds": 5,
                "success_cache_ttl_seconds": 86400,
                "cache_hits": "consume acquisition actions; no physical HTTP charge; admission policy reapplied",
                "cooldown": "shared Retry-After; fail before dispatch if wait exceeds 60 seconds",
                "arxiv_http_retries": "429/500/502/503/504: up to two retries; 15s then 30s minimum, honor Retry-After, stop if over 60s",
            },
            "evidence_access": (
                "arXiv abstracts and bounded HTML/PDF excerpts; OpenAlex graph edges only, "
                "at most 30 neighbors hydrated and policy-checked through arXiv"
                if settings.architecture in {"mot", "tools_adaptive", "tools_fixed", "tools_gap",
                                             "planner_tools", "planner_fixed"} else
                "arXiv titles and abstracts; no full-paper access"
            ),
            "delegation_bound": (
                "none; one native planner per round, two rounds of two acquisition slots"
                if settings.architecture.startswith("planner_") else
                "two rounds, at most two tasks per round, one acquisition action per task; no recursion"
            ),
            "ablation": (
                "native two-round loop and first-round query planner; round-two planner emits "
                "two actions; planner_tools chooses search/hop/read, planner_keyword restricts "
                "actions to search, planner_fixed requires hop/read when seeds exist; "
                "no gap ledger, specialists, pinning, or new early-stop policy"
                if settings.architecture.startswith("planner_") else
                "one coordinator, no specialists or pinning; tools_keyword permits only keyword search; "
                "tools_fixed enforces search/search/hop/read; tools_adaptive chooses each action; "
                "tools_gap adds evidence needs, direct-seed checks, outcome feedback and stopping"
                if settings.architecture.startswith("tools_") else
                "same router, tasks and backbone; all specialist workflows replaced with broad mapping"
            ),
            "fallback": "none; interrupted filter_rank or synthesis fails rather than substituting unranked sources",
            "quality_evaluation_performed": False,
        } if isinstance(limits, MatchedLimits) else None),
    })
    return check(destination)


def check(bundle):
    frozen = json.loads((bundle / "freeze.json").read_text())
    if frozen["code_sha256"] != code_manifest():
        raise GuardError("Runtime code/dependency lock differs from the release")
    for name, digest in frozen["release_sha256"].items():
        if sha(bundle / name) != digest:
            raise GuardError("A released input/config changed")
    _, overlay = materialize(ROOT / "third_party/deepscholar-bench", ROOT / ".cache/deepscholar-overlays")
    if frozen["overlay"] != overlay:
        raise GuardError("Upstream overlay differs from the release")
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("freeze")
    for flag in ("request", "scope", "config", "limits", "destination"):
        prep.add_argument("--" + flag, type=Path, required=True)
    prep.add_argument("--probe-query", type=Path)
    verify = sub.add_parser("check")
    verify.add_argument("--bundle", type=Path, required=True)
    provider = sub.add_parser("provider-check")
    provider.add_argument("--bundle", type=Path, required=True)
    provider.add_argument("--output", type=Path, required=True)
    live = sub.add_parser("execute")
    live.add_argument("--bundle", type=Path, required=True)
    live.add_argument("--output", type=Path, required=True)
    live.add_argument("--tokenizer", type=Path, required=True)
    live.add_argument("--backend", required=True)
    live.add_argument("--authorize-live", action="store_true", required=True)
    live.add_argument("--provider-preflight", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.request, args.scope, args.config, args.limits, args.destination, args.probe_query)
        print("Single-case release frozen; no inference launched.")
    elif args.command == "check":
        check(args.bundle)
        print("Release code, inputs, upstream overlay and dependency lock match.")
    elif args.command == "provider-check":
        check(args.bundle)
        from .provider_preflight import probe
        request = Request.from_dict(json.loads((args.bundle / "request.json").read_text()))
        limits = load_limits(args.bundle / "limits.yaml")
        query = json.loads((args.bundle / "probe-query.json").read_text())["query"]
        state = probe(request, limits, query, args.output, bundle_digest=sha(args.bundle / "freeze.json"))
        print(json.dumps({"provider_preflight": state["status"],
                          "access_mode": state.get("access_mode"),
                          "live_availability_verified": state.get("live_availability_verified", False),
                          "charged_retrievals": state["resources"]["retrieval_calls"]}))
        return 0 if state["status"] == "completed" else 1
    else:
        if not os.environ.get("SLURM_JOB_ID"):
            raise GuardError("Live readiness execution requires a Slurm allocation")
        check(args.bundle)
        from tokenizers import Tokenizer
        from .runtime import load_runtime, run_guarded
        from .environment import QWEN_TOKENIZER_SHA256
        # Caller supplies cached tokenizer.json; never fetch missing files.
        if sha(args.tokenizer) != QWEN_TOKENIZER_SHA256:
            raise GuardError("Tokenizer differs from the approved cached Qwen snapshot")
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        request = Request.from_dict(json.loads((args.bundle / "request.json").read_text()))
        settings = replace(
            Settings(**yaml.safe_load((args.bundle / "config.yaml").read_text())),
            api_base=args.backend,
        )
        limits = load_limits(args.bundle / "limits.yaml")
        from .provider_preflight import validate
        preflight = validate(json.loads(args.provider_preflight.read_text()), limits, sha(args.bundle / "freeze.json"))
        load_runtime(ROOT / "third_party/deepscholar-bench", ROOT / ".cache/deepscholar-overlays")
        result = asyncio.run(run_guarded(
            request, settings, limits, ROOT / "third_party/deepscholar-bench",
            ROOT / ".cache/deepscholar-overlays", args.output, tokenizer=tokenizer,
            model_key="local", tavily_key=os.environ.get("TAVILY_API_KEY"),
            provider_preflight=preflight,
            profile=isinstance(limits, ObservationLimits),
        ))
        _write_json(args.output / "tokenizer-provenance.json", {
            "sha256": sha(args.tokenizer), "local_file": str(args.tokenizer),
        })
        print(json.dumps(result, indent=2))
        return 0 if result["status"] == "completed" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
