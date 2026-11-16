"""Reproduce provider-error masking offline, without model calls or live HTTP."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
os.environ["OPENAI_AGENTS_DISABLE_TRACING"] = "1"

import asyncio
import importlib
import json
import logging
from pathlib import Path
import socket
from types import SimpleNamespace
from unittest.mock import patch

import httpx

# Forbid every network connection, including loopback. Only MockTransport runs.
def forbidden(*args, **kwargs):
    raise AssertionError("No network in the offline failure reproducer")
socket.socket.connect = forbidden
socket.socket.connect_ex = forbidden

from experiments.deepscholar_baseline.budget import Ledger, Limits
from experiments.deepscholar_baseline.integration import Request
from experiments.deepscholar_baseline.retrieval import Retrieval
from experiments.deepscholar_baseline.runtime import load_runtime


async def reproduce():
    root = Path(__file__).resolve().parents[1]
    load_runtime(root / "third_party/deepscholar-bench", root / ".cache/deepscholar-overlays")
    agent = importlib.import_module("deepscholar_base.search.agentic_search")
    from agents import RunContextWrapper
    from agents.tool_context import ToolContext
    # Do not print the upstream log strings: the structural result is sufficient.
    logger = logging.getLogger("offline-provider-reproducer")
    logger.disabled = True
    config = SimpleNamespace(per_query_max_search_results_count=3, logger=logger)
    ledger = Ledger(Limits(262144, 64, 12, 40960, 4096))
    retrieval = Retrieval(
        Request("fixture", "researchqa", "OPAQUE_OFFLINE"),
        ledger, client=httpx.Client(transport=httpx.MockTransport(
            lambda request: httpx.Response(429, headers={"Retry-After": "60"}, text="offline fixture")
        )),
    )

    def context():
        return RunContextWrapper(context=agent.AgentContext(config, None, None, []))

    with patch.object(agent, "web_search", retrieval.search):
        direct_errors = []
        for _ in range(2):
            try:
                await agent._search(context(), agent.ToolTypes.ARXIV, ["OPAQUE_OFFLINE"])
            except Exception as exc:
                direct_errors.append({
                    "type": type(exc).__name__,
                    "is_len_none_failure": isinstance(exc, TypeError) and "has no len" in str(exc),
                })
        arguments = json.dumps({"queries": ["OPAQUE_OFFLINE"]})
        tool_context = ToolContext(
            context=context().context, tool_name="search_arxiv",
            tool_call_id="offline-fixture", tool_arguments=arguments,
        )
        reply = await agent.search_arxiv.on_invoke_tool(tool_context, arguments)
    return {
        "fixture_only": True, "live_http_calls": 0, "model_calls": 0,
        "scripted_429_attempts": ledger.retrieval_calls,
        "fatal_latched": ledger.fatal is not None,
        "retrieval_audit_entries": len(retrieval.audit),
        "direct_search_errors": direct_errors,
        "sdk_reply_characters": len(reply),
        "sdk_reply_contains_429": "429" in reply,
        "sdk_reply_suggests_try_again": "try again" in reply.lower(),
    }


if __name__ == "__main__":
    result = asyncio.run(reproduce())
    output = Path("reports/deepscholar-baseline-integration/provider-investigation/offline-error-path.json")
    with output.open("x") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(json.dumps(result, indent=2))
