"""Native DeepScholar I/O, without DR-Tulu prompts, citation rewriting, or judges.

The initial runner is offline-only. Runtime dependencies and retrieval-policy /
global-budget enforcement must be validated before adding a live entry point.
"""

import hashlib
import importlib
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

PIN = "c95413b3b2f3255b461b90d0ce650f685ae2d1ff"
STAGES = ("search_lm", "filter_lm", "taxonomize_lm", "generation_lm")
BENCHMARKS = {"researchqa", "deepscholar", "drb2"}


@dataclass(frozen=True)
class Request:
    """Explicitly released task only: no answers, nuggets, or rubric fields."""

    example_id: str
    benchmark: str
    prompt: str
    cutoff: str | None = None
    row_index: int | None = None
    blocked_urls: tuple[str, ...] = ()
    blocked_titles: tuple[str, ...] = ()
    original_id: str | None = None
    task_index: int | None = None

    def __post_init__(self):
        if self.example_id in {".", ".."} or not re.fullmatch(r"[A-Za-z0-9_.-]+", self.example_id):
            raise ValueError("example_id must be a safe single path component")
        if self.benchmark not in BENCHMARKS or not self.prompt.strip():
            raise ValueError("Expected a supported benchmark and nonempty prompt")
        if self.cutoff:
            datetime.strptime(self.cutoff, "%Y-%m-%d")
        if self.benchmark == "deepscholar" and (
            not self.cutoff or type(self.row_index) is not int or self.row_index < 0
        ):
            raise ValueError("DeepScholar requires cutoff and nonnegative row_index")
        if not all(isinstance(s, str) for s in (*self.blocked_urls, *self.blocked_titles)):
            raise ValueError("Blocked-source metadata must contain strings")

    @classmethod
    def from_dict(cls, value):
        # Unknown fields fail, rather than silently propagating evaluation data.
        value = dict(value)
        for key in ("blocked_urls", "blocked_titles"):
            value[key] = tuple(value.get(key, ()))
        return cls(**value)


@dataclass(frozen=True)
class Settings:
    model: str
    api_base: str
    search_mode: str
    max_tokens_per_call: int
    max_context_tokens: int
    enable_web_search: bool
    search_steps: int
    queries_per_step: int
    results_per_query: int
    final_sources: int
    search_attempts: int = 1
    temperature: float = 0.0
    categorize_references: bool = True
    generate_category_summary: bool = True
    generate_insights: bool = True
    max_report_tokens: int | None = 4096
    architecture: str = "deepscholar"
    # mot_hop only: round 1 runs `seed_searches` arXiv searches, then the router spends
    # `hop_actions` citation hops. A hop may follow a paper's references only while the
    # paper's hop depth (citation links from a search result) is below `max_hop_depth`.
    # hop_actions = max_hop_depth = 0 is the one-search control: round 1 only, no hops.
    seed_searches: int | None = None
    hop_actions: int | None = None
    max_hop_depth: int | None = None
    # Which papers the router may follow: "router" (default) offers every eligible seed;
    # "deepest" (forced chain) offers only the eligible seeds at the greatest hop depth, so
    # the chain goes deeper whenever the last hop yielded a selected paper.
    hop_policy: str | None = None
    # Evidence corpus for every arm's paper search and for citation hops: "arxiv" (arXiv
    # papers only), or a wide index of papers with abstracts, arXiv or not:
    # "semantic_scholar" or "openalex".
    corpus: str = "arxiv"

    def __post_init__(self):
        if self.architecture not in {"deepscholar", "simple", "mot", "mot_no_specialization", "mot_hop"}:
            raise ValueError("Unknown comparison architecture")
        if self.corpus not in {"arxiv", "semantic_scholar", "openalex"}:
            raise ValueError("corpus must be arxiv, semantic_scholar or openalex")
        hop = (self.seed_searches, self.hop_actions, self.max_hop_depth)
        if self.architecture == "mot_hop":
            if (any(type(v) is not int for v in hop) or self.seed_searches <= 0
                    or self.hop_actions < 0 or self.max_hop_depth < 0
                    or (self.hop_actions == 0) != (self.max_hop_depth == 0)):
                raise ValueError("mot_hop needs positive integer seed_searches, hop_actions and "
                                 "max_hop_depth (or hop_actions = max_hop_depth = 0 for the one-search control)")
            if self.seed_searches + self.hop_actions > 4:
                raise ValueError("Searches plus citation hops share the four-acquisition limit")
            if self.max_hop_depth > self.hop_actions:
                # Each hop goes at most one link deeper, so this depth could never bind.
                raise ValueError("max_hop_depth cannot exceed hop_actions")
            if self.hop_policy not in (None, "router", "deepest"):
                raise ValueError("hop_policy must be router or deepest")
            if self.hop_policy == "deepest" and self.hop_actions == 0:
                raise ValueError("A seed policy needs citation hops")
        elif any(v is not None for v in (*hop, self.hop_policy)):
            raise ValueError("Citation-hop settings apply only to the mot_hop architecture")
        if not self.model or not self.api_base.startswith(("http://", "https://")):
            raise ValueError("An explicit model and API endpoint are required")
        if self.search_mode not in {"agentic", "recursive"}:
            raise ValueError("Unknown search mode")
        for key in (
            "max_tokens_per_call", "max_context_tokens", "search_steps",
            "queries_per_step", "results_per_query", "final_sources", "search_attempts",
        ):
            if type(getattr(self, key)) is not int or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if self.max_report_tokens is not None and (
            type(self.max_report_tokens) is not int or self.max_report_tokens <= 0
        ):
            raise ValueError("max_report_tokens must be positive or explicitly unset")
        if self.max_tokens_per_call >= self.max_context_tokens:
            raise ValueError("Output allowance must be below context length")


def verify_upstream(path: Path) -> dict:
    """Do not import a different or locally patched upstream by accident."""
    path = path.resolve()
    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(path), *args], text=True
        ).strip()
    if git("rev-parse", "HEAD") != PIN:
        raise ValueError("DeepScholar upstream revision does not match the pin")
    changes = git("status", "--porcelain", "--untracked-files=no")
    if changes:
        raise ValueError("Upstream has tracked modifications; preserve them separately")
    sources = sorted((path / "deepscholar_base").rglob("*.py"))
    if not sources:
        raise ValueError("Missing upstream pipeline sources")
    return {
        "commit": PIN,
        "python_sha256": {
            str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources
        },
    }


def load_upstream(path: Path):
    verify_upstream(path)
    path = path.resolve()
    # Import selection must be made before any DeepScholar module has loaded.
    for name, module in tuple(sys.modules.items()):
        if name == "deepscholar_base" or name.startswith("deepscholar_base."):
            location = getattr(module, "__file__", None)
            if not location or not Path(location).resolve().is_relative_to(path):
                raise RuntimeError("A different DeepScholar installation is already loaded")
    sys.path.insert(0, str(path))
    return importlib.import_module("deepscholar_base.deepscholar_base")


def build_configs(settings: Settings, api_key: str, lm_factory, configs_factory):
    """Pass one backbone explicitly to EVERY stage; no upstream hosted default.

    Separate LM objects keep stage usage separate. Explicit stage objects also
    avoid the upstream validator's derived-LM kwargs/max-token mutation.
    """
    if not api_key:
        raise ValueError("An explicit API key (or local-server placeholder) is required")

    def lm():
        return lm_factory(
            model=settings.model,
            api_base=settings.api_base,
            api_key=api_key,
            max_tokens=settings.max_tokens_per_call,
            max_ctx_len=settings.max_context_tokens,
            temperature=settings.temperature,
        )

    return configs_factory(
        lm=lm(),
        **{stage: lm() for stage in STAGES},
        use_agentic_search=settings.search_mode == "agentic",
        use_responses_model=False,
        enable_web_search=settings.enable_web_search,
        num_search_steps=settings.search_steps,
        num_search_queries_per_step_per_corpus=settings.queries_per_step,
        per_query_max_search_results_count=settings.results_per_query,
        final_max_results_count=settings.final_sources,
        max_search_retries=settings.search_attempts,
        categorize_references=settings.categorize_references,
        generate_category_summary=settings.generate_category_summary,
        generate_insights=settings.generate_insights,
    )


def _redact(value: Any, secrets=()):
    if isinstance(value, dict):
        return {
            k: "[REDACTED]" if any(t in str(k).lower() for t in (
                "api_key", "authorization", "password", "secret"
            )) else _redact(v, secrets)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact(v, secrets) for v in value]
    if isinstance(value, str):
        for secret in secrets:
            if secret:
                value = value.replace(secret, "[REDACTED]")
    return value


def _write_json(path: Path, value, secrets=()):
    path.write_text(
        json.dumps(_redact(value, secrets), ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


async def run_one(request: Request, configs, pipeline, output: Path, *, secrets=(), on_created=None):
    """Run a supplied upstream callable and preserve failures and native artifacts.

    This lower-level function does NOT enforce retrieval policy or a total budget;
    it is not a live-run authorization gate. The initial CLI supplies only an
    offline fixture pipeline. Each destination is exclusive, never resumed.
    """
    output.mkdir(parents=True, exist_ok=False)
    if on_created:
        on_created()
    _write_json(output / "request.json", asdict(request), secrets)
    report, docs, stats = "", None, {}
    error = None
    try:
        report, docs, stats = await pipeline(
            topic=request.prompt,
            end_date=datetime.strptime(request.cutoff, "%Y-%m-%d") if request.cutoff else None,
            configs=configs,
        )
        if stats.get("error"):
            raise RuntimeError(str(stats["error"]))
        if not report or docs is None or docs.empty:
            raise RuntimeError("Upstream returned an empty report or source set")
        missing = {"title", "url", "snippet"} - set(docs.columns)
        if missing:
            raise RuntimeError(f"Missing source columns: {sorted(missing)}")
        # This is the native cited narrative, not the appended source tables.
        if not isinstance(stats.get("intro_section"), str) or not stats["intro_section"].strip():
            raise RuntimeError("Upstream did not return its native intro_section")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        _write_json(output / "stats.json", stats, secrets)
        (output / "report.md").write_text(_redact(report or "", secrets), encoding="utf-8")
        if docs is not None:
            # Preserve all native source columns, not just evaluator fields.
            _write_json(output / "sources.json", docs.to_dict(orient="records"), secrets)
        if error is None:
            (output / "intro.md").write_text(
                _redact(stats["intro_section"], secrets), encoding="utf-8"
            )
            # Match upstream's native export; benchmark-specific conversions
            # belong in separate, validated adapters, not citation tag rewriting.
            docs.map(lambda v: _redact(v, secrets)).to_csv(output / "paper.csv", index=False)
        outcome = {
            "example_id": request.example_id,
            "benchmark": request.benchmark,
            "status": "failed" if error else "completed",
            "error": error,
            "source_count": 0 if docs is None else len(docs),
            "narrative_artifact": None if error else "intro.md",
            "retrieval_policy_enforced": False,
            "global_budget_enforced": False,
        }
        _write_json(output / "outcome.json", outcome, secrets)
    return outcome
