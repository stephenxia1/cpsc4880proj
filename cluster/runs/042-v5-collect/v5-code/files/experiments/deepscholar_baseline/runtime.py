"""Guarded baseline runtime. Importing/preparing never runs a research task."""

from contextlib import contextmanager, nullcontext
from dataclasses import replace
import importlib
import json
import os
from pathlib import Path
import re
import sys
import secrets as secret_tokens
import time
import threading

from .budget import GuardError, Ledger, MatchedLimits, MatchedLedger
from .gateway import ModelGateway
from .integration import STAGES, _write_json, _redact, build_configs, run_one
from .overlay import materialize
from .retrieval import Retrieval
from mot.policy import normalize_url

_EXPANDED_CITATION_RE = re.compile(r"\\?\[\[[^\]]+\]\([^)]+\)\\?\]")


def _narrative_for_length_check(narrative: str) -> str:
    """Normalize postprocessed citation links back to '[0]' before checking max_report_tokens."""
    return _EXPANDED_CITATION_RE.sub("[0]", narrative)


def load_runtime(upstream: Path, cache: Path):
    path, manifest = materialize(upstream, cache)
    path = path.resolve()
    for name, module in tuple(sys.modules.items()):
        if name == "deepscholar_base" or name.startswith("deepscholar_base."):
            location = getattr(module, "__file__", None)
            if not location or not Path(location).resolve().is_relative_to(path):
                raise GuardError("Another upstream/overlay is already imported; use a fresh process")
    sys.path.insert(0, str(path))
    return importlib.import_module("deepscholar_base.deepscholar_base"), manifest


@contextmanager
def bind_retrieval(retrieval):
    """All direct imported references in BOTH upstream search implementations."""
    modules = [
        importlib.import_module("deepscholar_base.search.agentic_search"),
        importlib.import_module("deepscholar_base.search.recursive_search"),
    ]
    saved = []
    try:
        for module in modules:
            for name, fn in (("web_search", retrieval.search), ("web_extract", retrieval.extract)):
                if hasattr(module, name):
                    saved.append((module, name, getattr(module, name)))
                    setattr(module, name, fn)
        yield
    finally:
        for module, name, value in saved:
            setattr(module, name, value)


def validate_request(request, settings):
    if request.benchmark == "deepscholar":
        if settings.enable_web_search or not request.blocked_urls:
            raise GuardError("DeepScholar requires arXiv-only access and explicit query-paper exclusion")
    if request.benchmark == "researchqa" and not request.original_id:
        raise GuardError("ResearchQA requires its original scoring ID")
    if request.benchmark == "drb2" and (
        type(request.task_index) is not int or request.task_index < 0
    ):
        raise GuardError("DRB II requires an explicit task index")


async def run_guarded(
    request, settings, limits, upstream, cache, output, *,
    tokenizer, model_key, tavily_key=None, model_client=None, retrieval_client=None,
    provider_preflight=None,
    acquisition_replay=None,
    acquisition_only=False,
    profile=False,
):
    """One task per process; caller must explicitly authorize any live transports.

    Unit tests supply in-process fake backends. This function never downloads
    model weights/tokenizers or reads a benchmark dataset.
    """
    validate_request(request, settings)
    if profile != (limits.total_model_tokens is None):
        raise GuardError("Observation limits and profiling mode must agree")
    if limits.context_tokens != settings.max_context_tokens or limits.output_tokens != settings.max_tokens_per_call:
        raise GuardError("Resource and model configuration disagree")
    if output.exists():
        raise FileExistsError(output)
    from .environment import verify_environment, lock_path
    environment = verify_environment(lock_path())
    module, manifest = load_runtime(upstream, cache)
    import lotus
    from lotus.models import LM
    from deepscholar_base.configs import Configs  # Runtime must be prepared first.
    from agents import set_tracing_disabled
    set_tracing_disabled(True)
    matched = isinstance(limits, MatchedLimits)
    if settings.architecture != "deepscholar" and not matched:
        raise GuardError("Alternative architectures require matched-budget mode")
    pilot = (acquisition_replay or {}).get("pilot_policy")
    if acquisition_only != bool(pilot) or (pilot and not matched):
        raise GuardError("Acquisition-only mode requires a matched pilot replay")
    postfilter_hop = settings.architecture == "postfilter_hop"
    facet_mot = settings.architecture == "facet_mot"
    facet_mot_outline = settings.architecture == "facet_mot_outline"
    facet_mot_v2 = settings.architecture == "facet_mot_v2"
    facet_mot_v3 = settings.architecture == "facet_mot_v3"
    facet_mot_v4 = settings.architecture == "facet_mot_v4"
    facet_mot_v4_no_outline = settings.architecture == "facet_mot_v4_no_outline"
    facet_mot_v5 = settings.architecture == "facet_mot_v5"
    acquisition_limit = (
        7 if facet_mot_v2 else (
            6 if (facet_mot or facet_mot_outline) else (
                5 if pilot == "hop_fallback" or postfilter_hop or facet_mot_v3 or facet_mot_v4 or facet_mot_v4_no_outline or facet_mot_v5 else 4
            )
        )
    )
    ledger = MatchedLedger(limits, acquisition_limit=acquisition_limit) if matched else Ledger(limits)
    if provider_preflight is not None:
        # CLI validates release hash/freshness first. Include the discarded
        # availability query in this run's SAME resource ceiling.
        prior = provider_preflight["resources"]
        if prior["limits"] != ledger.snapshot()["limits"] or prior["fatal"] is not None:
            raise GuardError("Invalid initial provider budget state")
        ledger.retrieval_calls = prior["retrieval_calls"]
        ledger.events = list(prior["events"])
    retrieval = Retrieval(request, ledger, enable_web=settings.enable_web_search,
                          tavily_key=tavily_key, client=retrieval_client)
    retrieval.acquisition_replay = acquisition_replay
    if provider_preflight is not None:
        retrieval.audit = [{"operation": "preflight", "charged_attempts": ledger.retrieval_calls}]
    frontend_key = secret_tokens.token_urlsafe(24)
    gateway = ModelGateway(ledger, settings.api_base, settings.model, model_key,
                           client=model_client, frontend_key=frontend_key)
    gateway.verify_backend()  # Metadata only; no inference.
    # A local placeholder is not a secret: replacing "local" in source prose
    # would silently corrupt the native answer.
    secrets = (model_key if model_key not in {"local", "gateway-local"} else "",
               tavily_key or "", os.environ.get("OPENALEX_API_KEY", ""), frontend_key)
    owned = False
    artifact_lock = threading.Lock()
    def append(name, value):
        with artifact_lock:
            with (output / name).open("a", encoding="utf-8") as f:
                f.write(json.dumps(_redact(value, secrets), ensure_ascii=False, default=str) + "\n")
                f.flush()
                os.fsync(f.fileno())
    def created():
        nonlocal owned
        owned = True
        _write_json(output / "runtime-settings.json", vars(settings), secrets)
        _write_json(output / "upstream-overlay.json", manifest, secrets)
        _write_json(output / "environment.json", environment, secrets)
        if provider_preflight is not None:
            _write_json(output / "provider-preflight.json", provider_preflight, secrets)
        ledger.journal = lambda value: append("resource-journal.jsonl", value)
        gateway.trace = lambda value: append("model-trace.RESTRICTED.jsonl", value)
    previous_lm, previous_cache = lotus.settings.lm, lotus.settings.enable_cache
    from .profiling import instrument_stages, bound_paper_queries, measure_stage
    stage_metrics = []
    filter_substages = []
    comparison_audit = []
    from .comparison import install_search, run_pipeline
    pipeline_seconds = None
    try:
        with gateway.serve() as base, bind_retrieval(retrieval), \
                (install_search(module, settings.architecture, retrieval, ledger, comparison_audit)
                 if matched else nullcontext()), \
                instrument_stages(module, ledger, stage_metrics), bound_paper_queries(profile or matched):
            routed = replace(settings, api_base=base)
            def lm_factory(**kwargs):
                return LM(**kwargs, tokenizer=tokenizer, max_batch_size=64 if profile or matched else 1, num_retries=0)
            configs = build_configs(routed, frontend_key, lm_factory, Configs)
            configs = configs.model_copy(update={"agent_max_turns": limits.model_calls or 100})
            lotus.settings.configure(enable_cache=False)

            async def pipeline(**kwargs):
                nonlocal pipeline_seconds
                started = time.monotonic()
                try:
                    if matched:
                        report, docs, stats = await run_pipeline(
                            module, ledger, retrieval, comparison_audit, acquisition_only=acquisition_only,
                            postfilter_hop=postfilter_hop, facet_mot=facet_mot,
                            facet_mot_outline=facet_mot_outline, facet_mot_v2=facet_mot_v2,
                            facet_mot_v3=facet_mot_v3, facet_mot_v4=facet_mot_v4,
                            facet_mot_v4_no_outline=facet_mot_v4_no_outline,
                            facet_mot_v5=facet_mot_v5,
                            measure=lambda stage: measure_stage(ledger, filter_substages, stage), **kwargs)
                    else:
                        report, docs, stats = await module.deepscholar_base(**kwargs)
                finally:
                    pipeline_seconds = time.monotonic() - started
                ledger._check()
                if docs is not None:
                    if any(normalize_url(str(url)) not in retrieval.sources for url in docs["url"]):
                        raise GuardError("Upstream returned an unadmitted source")
                narrative = stats.get("intro_section", "")
                if settings.max_report_tokens is not None and len(tokenizer.encode(_narrative_for_length_check(narrative)).ids) > settings.max_report_tokens:
                    raise GuardError("Native narrative exceeds the declared output-length limit")
                return report, docs, stats
            outcome = await run_one(request, configs, pipeline, output, secrets=secrets, on_created=created,
                                    acquisition_only=acquisition_only)
    finally:
        lotus.settings.configure(lm=previous_lm, enable_cache=previous_cache)
        # run_one creates the exclusive directory. Preserve preflight failures
        # before that in caller diagnostics rather than creating/resuming runs.
        if owned:
            if matched:
                _write_json(output / "source-findings.json", retrieval.findings, secrets)
                _write_json(output / "comparison-source-pool.RESTRICTED.json",
                            list(retrieval.sources.values()), secrets)
            _write_json(output / "resources.json", ledger.snapshot(), secrets)
            _write_json(output / "retrieval-audit.json", retrieval.audit, secrets)
            _write_json(output / "upstream-overlay.json", manifest, secrets)
            _write_json(output / "runtime-settings.json", vars(settings), secrets)
            _write_json(output / "environment.json", environment, secrets)
            _write_json(output / "profile-metrics.json", {
                "pipeline_elapsed_seconds": pipeline_seconds, "stages": stage_metrics,
                **({"filter_rank_substages": filter_substages} if (postfilter_hop or facet_mot or facet_mot_outline or facet_mot_v2 or facet_mot_v3 or facet_mot_v4 or facet_mot_v4_no_outline or facet_mot_v5) else {}),
                "mode": "matched" if matched else ("observation" if profile else "guarded"),
                "architecture": settings.architecture,
                "comparison_audit": comparison_audit,
                "shared_resource_caps_enforced": limits.total_model_tokens is not None,
            }, secrets)
    outcome.update(retrieval_policy_enforced=True, architecture=settings.architecture,
                   global_budget_enforced=limits.total_model_tokens is not None,
                   output_limit_enforced=settings.max_report_tokens is not None, overlay=manifest["version"])
    _write_json(output / "outcome.json", outcome, secrets)
    return outcome
