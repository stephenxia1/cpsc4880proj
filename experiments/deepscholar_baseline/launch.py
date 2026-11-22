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
        # The agreed ceiling is 300k. OpenAlex's long abstracts make filter/rank too costly for
        # it (three arms ran out in matched-300k-openalex-v1), so that corpus alone may declare
        # 600k (configs/deepscholar_baseline/matched_600k.yaml), still shared by every arm.
        allowed = [MatchedLimits()]
        if settings.corpus == "openalex":
            allowed.append(MatchedLimits(total_model_tokens=600000))
        if isinstance(limits, MatchedLimits) and limits not in allowed:
            raise GuardError("Frozen comparison requires the agreed 300k token configuration "
                             "(600k is accepted only for the OpenAlex corpus)")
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
            "soft_planning_targets": {"search": int(0.4 * limits.total_model_tokens),
                                      "filter_rank": limits.total_model_tokens - int(0.4 * limits.total_model_tokens)
                                      - limits.synthesis_reserve_tokens,
                                      "synthesis_and_contingency": limits.synthesis_reserve_tokens},
            "acquisition_queries_max": 4,
            "results_per_query_max": 50,
            "final_sources_max": 30,
            "final_narrative_tokens_max": settings.max_report_tokens,
            "preflight_and_transport_retries": "separately audited physical attempts",
            "evidence_access": "arXiv titles and abstracts; no full-paper access",
            "delegation_bound": "two rounds, at most two tasks per round, one query per task; no recursion",
            "ablation": "same router, tasks and backbone; all specialist workflows replaced with broad mapping",
            "fallback": "none; interrupted filter_rank or synthesis fails rather than substituting unranked sources",
            "quality_evaluation_performed": False,
            "corpus": settings.corpus,
            **({"evidence_access": f"{'OpenAlex' if settings.corpus == 'openalex' else 'Semantic Scholar'} "
                                   "papers with abstracts (arXiv or not), for every arm's search and for "
                                   "citation hops; no full-paper access"}
               if settings.corpus != "arxiv" else {}),
            **(hop_contract(settings) if settings.architecture == "mot_hop" else {}),
        } if isinstance(limits, MatchedLimits) else None),
    })
    return check(destination)


def hop_contract(settings):
    """Contract fields that differ for the citation-hop arm."""
    return {
        "evidence_access": (
            "OpenAlex papers with abstracts for search and hops; reference lists from OpenAlex; "
            "no full-paper access" if settings.corpus == "openalex" else
            "Semantic Scholar papers with abstracts for search and hops; reference lists from the "
            "Semantic Scholar graph; no full-paper access" if settings.corpus == "semantic_scholar" else
            "arXiv titles and abstracts; reference lists from the Semantic Scholar graph, cited "
            "papers found on arXiv by linked id or verified title search; no full-paper access"),
        "delegation_bound": (f"round 1: at most {settings.seed_searches} search task(s), one query each; "
                             + (f"round 2: at most {settings.hop_actions} citation hop(s), one seed each; "
                                if settings.hop_actions else "no round 2 (one-search control); ")
                             + "no recursion"),
        "citation_hop": {
            "seed_searches": settings.seed_searches, "hop_actions": settings.hop_actions,
            "max_hop_depth": settings.max_hop_depth,
            "seed_policy": (None if not settings.hop_actions else
                            "forced chain: only the eligible seeds at the greatest hop depth are offered"
                            if settings.hop_policy == "deepest" else
                            "router: any selected, not yet followed seed below max_hop_depth"),
            "accounting": "each search and each hop is one of the four acquisition actions",
            "direction": "backward references only (papers the seed cites), never forward citations",
            "results_per_hop_max": 50,
        },
    }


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
        corpus = Settings(**yaml.safe_load((args.bundle / "config.yaml").read_text())).corpus
        state = probe(request, limits, query, args.output, bundle_digest=sha(args.bundle / "freeze.json"),
                      corpus=corpus, s2_key=os.environ.get("S2_API_KEY") or None,
                      openalex_key=os.environ.get("OPENALEX_API_KEY") or None)
        print(json.dumps({"provider_preflight": state["status"], "charged_retrievals": state["resources"]["retrieval_calls"]}))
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
        if settings.corpus == "openalex" and not os.environ.get("OPENALEX_API_KEY"):
            # Keyless OpenAlex allows about 100 searches a day, fewer than one sweep needs.
            raise GuardError("The OpenAlex corpus needs OPENALEX_API_KEY in the environment")
        if ((settings.architecture == "mot_hop" or settings.corpus == "semantic_scholar")
                and not os.environ.get("S2_API_KEY")
                and os.environ.get("DS_ALLOW_UNKEYED_S2") != "yes"):
            # Unkeyed Semantic Scholar requests share a global rate limit; a 429 mid-run is
            # terminal, so refuse before loading the runtime rather than after the GPU is busy,
            # unless the caller explicitly accepts that risk. outcome.json records which it was.
            raise GuardError("mot_hop and the wide corpus need S2_API_KEY for Semantic Scholar "
                             "(or DS_ALLOW_UNKEYED_S2=yes to accept the shared unkeyed rate limit)")
        from .provider_preflight import validate
        preflight = validate(json.loads(args.provider_preflight.read_text()), limits, sha(args.bundle / "freeze.json"))
        load_runtime(ROOT / "third_party/deepscholar-bench", ROOT / ".cache/deepscholar-overlays")
        result = asyncio.run(run_guarded(
            request, settings, limits, ROOT / "third_party/deepscholar-bench",
            ROOT / ".cache/deepscholar-overlays", args.output, tokenizer=tokenizer,
            model_key="local", tavily_key=os.environ.get("TAVILY_API_KEY"),
            s2_key=os.environ.get("S2_API_KEY"),  # citation graph (mot_hop) and wide-corpus search
            openalex_key=os.environ.get("OPENALEX_API_KEY") or None,  # OpenAlex corpus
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
