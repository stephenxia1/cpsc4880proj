"""Observation-only instrumentation; no prompt changes or hidden model calls."""
from contextlib import contextmanager
import inspect
import time


@contextmanager
def measure_stage(ledger, metrics, stage):
    before, started = ledger.snapshot(), time.monotonic()
    try:
        yield
    finally:
        after = ledger.snapshot()
        metrics.append({
            "stage": stage, "elapsed_seconds": round(time.monotonic() - started, 6),
            **{k: after[k] - before[k] for k in (
                "model_calls", "retrieval_calls", "reported_tokens", "charged_tokens")},
        })


@contextmanager
def instrument_stages(module, ledger, metrics):
    names = {
        "search": "search",
        "filter": "filter_rank",
        "generate_intro_section": "synthesis",
        "categorize_references": "categorization",
        "generate_insights": "insights",
        "generate_final_report": "report_assembly",
    }
    originals = {}
    def wrap(original, stage):
        def finish(before, started):
            after = ledger.snapshot()
            metrics.append({
                "stage": stage, "elapsed_seconds": round(time.monotonic()-started, 6),
                **{key: after[key]-before[key] for key in (
                    "model_calls", "retrieval_calls", "reported_tokens", "charged_tokens",
                )},
            })
        if inspect.iscoroutinefunction(original):
            async def asynchronous(*args, **kwargs):
                before, started = ledger.snapshot(), time.monotonic()
                try:
                    return await original(*args, **kwargs)
                finally:
                    finish(before, started)
            return asynchronous
        def synchronous(*args, **kwargs):
            before, started = ledger.snapshot(), time.monotonic()
            try:
                return original(*args, **kwargs)
            finally:
                finish(before, started)
        return synchronous
    try:
        for name, stage in names.items():
            originals[name] = getattr(module, name)
            setattr(module, name, wrap(originals[name], stage))
        yield
    finally:
        for name, original in originals.items():
            setattr(module, name, original)


@contextmanager
def bound_paper_queries(enabled):
    """Enforce the paper's at-most-Q queries, even if a model returns extras."""
    if not enabled:
        yield
        return
    import importlib
    module = importlib.import_module("deepscholar_base.search.recursive_search")
    original = module._generate_queries
    async def bounded(*args, **kwargs):
        # Signature: topic, background, instruction, end_date, configs.
        configs = kwargs.get("configs") or args[4]
        return (await original(*args, **kwargs))[:configs.num_search_queries_per_step_per_corpus]
    module._generate_queries = bounded
    try:
        yield
    finally:
        module._generate_queries = original
