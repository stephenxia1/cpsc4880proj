"""Real upstream + LOTUS + Agents + HTTP gateway, with scripted providers.

No stage functions or semantic operators are replaced. Only external model /
retrieval responses are fixtures. No benchmark questions are constructed/run.
"""
import asyncio
from dataclasses import replace
import json
from pathlib import Path
import sys

import httpx
import pandas as pd
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
import yaml

from experiments.deepscholar_baseline.budget import Limits
from experiments.deepscholar_baseline.exports import export
from experiments.deepscholar_baseline.integration import Request, Settings
from experiments.deepscholar_baseline.runtime import load_runtime, run_guarded
from .test_guards import atom

ROOT = Path(__file__).resolve().parents[3]


class ScriptedBackend:
    def __init__(self, *, fail=False):
        self.calls = []
        self.query_count = 0
        self.agent_count = 0
        self.fail = fail

    def __call__(self, request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [
                {"id": "Qwen/Qwen3-8B", "max_model_len": 40960},
            ]})
        if self.fail:
            return httpx.Response(500, json={"error": {"message": "fixture failure"}})
        body = json.loads(request.content)
        self.calls.append(body)
        tools = body.get("tools")
        message, finish = None, "stop"
        if tools:
            self.agent_count += 1
            steps = [
                ("search_arxiv", {"queries": ["opaque_A"]}),
                ("search_arxiv", {"queries": ["opaque_B"]}),
                ("read_arxiv_abstracts", {"paper_ids": ["2001.00001"]}),
            ]
            if self.agent_count <= len(steps):
                name, args = steps[self.agent_count-1]
                message = dict(role="assistant", content=None, tool_calls=[{
                    "id": f"call_{self.agent_count}", "type": "function",
                    "function": dict(name=name, arguments=json.dumps(args)),
                }])
                finish = "tool_calls"
            else:
                content = "Fixture research background."
        else:
            fmt = json.dumps(body.get("response_format", {}))
            text = json.dumps(body.get("messages", []))
            if '"queries"' in fmt:
                content = json.dumps({"queries": [f"opaque_{'A' if self.query_count == 0 else 'B'}"]})
                self.query_count += 1
            elif '"categories"' in fmt:
                content = json.dumps({"categories": ["Fixture category"]})
            elif "json_object" in fmt:
                content = json.dumps({"key idea/summary": "Fixture insight."})
            elif "Document 1 or Document 2" in text:
                content = "Reasoning:\nFixture.\nAnswer: Document 1"
            elif "True" in text and "False" in text:
                content = "Reasoning:\nFixture.\nAnswer: True"
            elif "Output the number of the category" in text:
                content = "1"
            else:
                content = "Fixture cited narrative [1]."
        if message is None:
            message = dict(role="assistant", content=content)
        return httpx.Response(200, json={
            "id": f"chatcmpl-fixture-{len(self.calls)}", "object": "chat.completion",
            "created": 1, "model": "Qwen/Qwen3-8B",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        })


def fixture_retrieval(request):
    # Every fake query returns one source. Different rounds must accumulate.
    q = request.url.params.get("search_query", "")
    index = "2" if "opaque_B" in q else "1"
    return httpx.Response(200, content=atom([{
        "id": "http://arxiv.org/abs/2001.0000" + index,
        "title": "Opaque source " + index, "summary": "Opaque fixture evidence.",
        "published": "2020-01-01T00:00:00Z",
    }]))


def tokenizer():
    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "Fixture": 1}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return tok


@pytest.mark.parametrize("mode", ["recursive", "agentic"])
def test_real_pipeline_through_guarded_transports(tmp_path, mode):
    load_runtime(ROOT / "third_party/deepscholar-bench", ROOT / ".cache/deepscholar-overlays")
    settings = Settings(**yaml.safe_load(
        (ROOT / "configs/deepscholar_baseline/qwen3_8b_recursive.yaml").read_text()
    ))
    settings = replace(settings, search_mode=mode, max_tokens_per_call=512, final_sources=1)
    bounds = Limits(262144, 32, 12, settings.max_context_tokens, settings.max_tokens_per_call)
    backend = ScriptedBackend()
    run = tmp_path / mode
    outcome = asyncio.run(run_guarded(
        Request("offline", "researchqa", "OFFLINE_IO_SENTINEL", original_id="fixture-only"),
        settings, bounds, ROOT / "third_party/deepscholar-bench", ROOT / ".cache/deepscholar-overlays",
        run, tokenizer=tokenizer(), model_key="fixture-model-key",
        model_client=httpx.Client(transport=httpx.MockTransport(backend)),
        retrieval_client=httpx.Client(transport=httpx.MockTransport(fixture_retrieval)),
    ))
    assert outcome["status"] == "completed", (run / "stats.json").read_text()
    stats = json.loads((run / "stats.json").read_text())
    assert len(stats["search_try_1"]["pre_filter_search_results"]) == 2
    resources = json.loads((run / "resources.json").read_text())
    assert resources["model_calls"] == len(backend.calls)
    assert resources["charged_tokens"] == 120 * len(backend.calls)
    assert resources["fatal"] is None
    journal = [json.loads(line) for line in (run / "resource-journal.jsonl").read_text().splitlines()]
    assert any(event["phase"] == "model_dispatch" for event in journal)
    assert journal[-1]["charged_tokens"] == resources["charged_tokens"]
    traces = (run / "model-trace.RESTRICTED.jsonl").read_text().splitlines()
    assert len(traces) == 2 * len(backend.calls)
    assert resources["retrieval_calls"] == (3 if mode == "agentic" else 2)
    assert all(call["max_tokens"] == 512 for call in backend.calls)
    assert all(call["model"] == "Qwen/Qwen3-8B" for call in backend.calls)
    assert outcome["global_budget_enforced"] is True
    assert len(json.loads((run / "sources.json").read_text())) == 1
    assert "Research papers" not in (run / "intro.md").read_text()
    assert (run / "paper.csv").exists()
    for artifact in run.iterdir():
        assert "fixture-model-key" not in artifact.read_text()
    exported = export(run, tmp_path / "export")
    answer = json.loads((exported / "outputs.jsonl").read_text())
    assert answer["final_response"] == (run / "intro.md").read_text()


def test_actual_model_failure_stops_and_is_preserved(tmp_path):
    load_runtime(ROOT / "third_party/deepscholar-bench", ROOT / ".cache/deepscholar-overlays")
    settings = Settings(**yaml.safe_load(
        (ROOT / "configs/deepscholar_baseline/qwen3_8b_recursive.yaml").read_text()
    ))
    backend = ScriptedBackend(fail=True)
    run = tmp_path / "failed"
    result = asyncio.run(run_guarded(
        Request("offline", "researchqa", "OFFLINE_IO_SENTINEL", original_id="fixture"),
        settings, Limits(262144, 32, 12, 40960, 4096),
        ROOT / "third_party/deepscholar-bench", ROOT / ".cache/deepscholar-overlays",
        run, tokenizer=tokenizer(), model_key="fixture-model-key",
        model_client=httpx.Client(transport=httpx.MockTransport(backend)),
        retrieval_client=httpx.Client(transport=httpx.MockTransport(fixture_retrieval)),
    ))
    assert result["status"] == "failed"
    ledger = json.loads((run / "resources.json").read_text())
    assert ledger["model_calls"] == 1
    assert ledger["charged_tokens"] == 40960 + 4096
    assert not (run / "intro.md").exists()


@pytest.mark.parametrize("mode", ["recursive", "agentic"])
def test_actual_pipeline_cannot_escape_shared_call_cap(tmp_path, mode):
    load_runtime(ROOT / "third_party/deepscholar-bench", ROOT / ".cache/deepscholar-overlays")
    settings = replace(Settings(**yaml.safe_load(
        (ROOT / "configs/deepscholar_baseline/qwen3_8b_recursive.yaml").read_text()
    )), search_mode=mode)
    backend = ScriptedBackend()
    run = tmp_path / "capped"
    result = asyncio.run(run_guarded(
        Request("offline", "researchqa", "OFFLINE_IO_SENTINEL", original_id="fixture"),
        settings, Limits(262144, 1, 12, 40960, 4096),
        ROOT / "third_party/deepscholar-bench", ROOT / ".cache/deepscholar-overlays",
        run, tokenizer=tokenizer(), model_key="fixture-model-key",
        model_client=httpx.Client(transport=httpx.MockTransport(backend)),
        retrieval_client=httpx.Client(transport=httpx.MockTransport(fixture_retrieval)),
    ))
    assert result["status"] == "failed"
    assert len(backend.calls) == 1
    assert json.loads((run / "resources.json").read_text())["model_calls"] == 1
    assert not (run / "intro.md").exists()


def test_native_deepscholar_export_with_official_parser(tmp_path):
    from experiments.deepscholar_baseline.integration import run_one
    from experiments.deepscholar_baseline.budget import GuardError
    async def pipeline(**kwargs):
        return "report", pd.DataFrame([dict(
            title="Opaque fixture", url="https://arxiv.org/abs/2001.00001v2", snippet="Opaque evidence."
        )]), {"intro_section": "Fixture [source](https://arxiv.org/abs/2001.00001v2)."}
    run = tmp_path / "native"
    asyncio.run(run_one(Request("x", "deepscholar", "opaque", "2025-01-01", 0),
                        None, pipeline, run))
    dest = export(run, tmp_path / "export")
    sys.path.insert(0, str(ROOT / "third_party/deepscholar-bench"))
    from eval.parsers.deepscholar_base import DeepScholarBaseParser
    parser = DeepScholarBaseParser(str(dest / "deepscholar/input/0"), {"s_map_groundtruth": {}})
    assert parser.docs == [{"title": "Opaque fixture", "sent": "Opaque evidence."}]
    assert parser.clean_text == "Fixture [1]."
