"""Offline entry point. Deliberately has no live-run switch."""

import argparse
import asyncio
import importlib.util
import json
from pathlib import Path

from .integration import Request, Settings, run_one, verify_upstream

ROOT = Path(__file__).resolve().parents[2]


def preflight(upstream: Path, settings: Settings):
    provenance = verify_upstream(upstream)
    dependencies = {
        name: importlib.util.find_spec(name) is not None
        for name in ("lotus", "agents", "pandas", "pydantic", "litellm")
    }
    return {
        "upstream": provenance,
        "dependencies_importable": dependencies,
        "settings": vars(settings),
        "live_ready": False,
        "blockers": [
            "Run isolated Bouchet CPU dependency/offline preflight",
            "Verify cached Qwen tokenizer, vLLM chat/tool parsing and backend context metadata",
            "Run one explicitly authorized existing-question live readiness check",
        ],
        "baseline_identity": "pinned DeepScholar plus separately hashed compat-v1 overlay",
        "new_inference": False,
        "new_retrieval": False,
    }


async def offline_smoke(output: Path):
    """Fixture-only adapter exercise, not a model or upstream-pipeline run."""
    import pandas as pd

    async def fixture_pipeline(topic, end_date, configs):
        assert topic == "OFFLINE_IO_SENTINEL"
        docs = pd.DataFrame([{
            "title": "Offline fixture", "url": "https://example.invalid/source",
            "snippet": "Fixture text.", "date": "2020-01-01",
        }])
        intro = "Fixture report [1](https://example.invalid/source)."
        return intro + "\n## Research papers\nFixture table.", docs, {
            "intro_section": intro, "fixture_only": True,
            "total_usage": {"prompt_tokens": 0, "completion_tokens": 0},
        }

    return await run_one(
        Request("offline-io", "researchqa", "OFFLINE_IO_SENTINEL"),
        None, fixture_pipeline, output,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("preflight")
    check.add_argument("--upstream", type=Path, default=ROOT / "third_party/deepscholar-bench")
    check.add_argument("--config", type=Path, default=ROOT / "configs/deepscholar_baseline/qwen3_8b_recursive.yaml")
    smoke = sub.add_parser("offline-smoke")
    smoke.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "preflight":
        import yaml
        settings = Settings(**yaml.safe_load(args.config.read_text()))
        result = preflight(args.upstream, settings)
    else:
        result = asyncio.run(offline_smoke(args.output))
        result.update(fixture_only=True, new_inference=False, new_retrieval=False)
    print(json.dumps(result, indent=2))
    return 1 if result.get("status") == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
