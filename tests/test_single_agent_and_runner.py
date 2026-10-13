"""DR Tulu's single agent (upstream prompts and workflow) and the runner, with fakes."""

import argparse
import asyncio
import json

import yaml

from conftest import needs_upstream
from mot import benchmarks, run
from mot.benchmarks.base import Benchmark, Item
from mot.context import QueryState, query_scope
from mot.policy import ToolPolicy


@needs_upstream()
async def test_single_agent_uses_upstream_workflow(fake_backends):
    from mot.systems.single import SingleAgentSystem

    system = SingleAgentSystem({"model": "drtulu", "tools": {"use_browse_agent": True}}, tool_mode="default")
    state = QueryState(query_id="q", problem="How fast did solar grow?")
    with query_scope(state):
        result = await system("How fast did solar grow?", "researchqa")
    assert "Solar grew 30% in 2024." in result["final_response"]
    assert result["total_tool_calls"] == 1
    # DR Tulu's own system prompt and ResearchQA instructions were used.
    prompt = fake_backends["llm"][0][1]
    assert "research assistant who answers questions" in prompt and "write a short paragraph" in prompt


class FakeBench(Benchmark):
    name = "fake"

    def load(self):
        return [
            Item(id=f"q{i}", problem="How fast did solar grow?", dataset_name="researchqa",
                 policy=ToolPolicy.build(blocked_urls=["https://blocked.example.org/source"]), original={"i": i})
            for i in range(3)
        ]


async def test_runner_writes_outputs_traces_and_resumes(fake_backends, tmp_path, monkeypatch):
    monkeypatch.setattr(benchmarks, "get", lambda name: FakeBench())
    from test_harness import CONFIG

    system_file = tmp_path / "mot_test.yaml"
    system_file.write_text(yaml.safe_dump({"name": "mot_test", **CONFIG}))
    args = argparse.Namespace(system=system_file, benchmark="researchqa", replicate=0, limit=2, ids=None,
                              concurrency=2, out=str(tmp_path / "results"), run_id=None, force=False,
                              query_timeout=600)
    run_dir = await run.run(args)
    assert run_dir.name == "fake__mot_test__r0"

    rows = [json.loads(l) for l in (run_dir / "outputs.jsonl").read_text().splitlines()]
    assert sorted(r["example_id"] for r in rows) == ["q0", "q1"]
    assert all(r["meta"]["tool_calls_used"] == 1 for r in rows)
    cited = rows[0]["final_response"].split('id="')[1].split('"')[0]
    assert rows[0]["sources"][cited]["url"] == "https://example.com/solar"
    traces = [json.loads(l) for l in (run_dir / "traces.jsonl").read_text().splitlines()]
    assert {t["example_id"] for t in traces} == {"q0", "q1"}

    # A rerun without --limit only runs the missing query.
    n_llm = len(fake_backends["llm"])
    args.limit, args.run_id = None, None
    await run.run(args)
    rows = [json.loads(l) for l in (run_dir / "outputs.jsonl").read_text().splitlines()]
    assert sorted(r["example_id"] for r in rows) == ["q0", "q1", "q2"]
    assert len(fake_backends["llm"]) - n_llm == (n_llm // 2)  # exactly one more query's calls


async def test_runner_abandons_a_stuck_query(tmp_path, monkeypatch):
    class Stuck:
        async def __call__(self, problem, dataset_name):
            await asyncio.sleep(30)

    monkeypatch.setattr(benchmarks, "get", lambda name: FakeBench())
    monkeypatch.setattr(run.systems, "build", lambda config, tool_mode: Stuck())
    system_file = tmp_path / "stuck.yaml"
    system_file.write_text(yaml.safe_dump({"name": "stuck", "type": "single_agent"}))
    args = argparse.Namespace(system=system_file, benchmark="researchqa", replicate=0, limit=1, ids=None,
                              concurrency=1, out=str(tmp_path / "results"), run_id=None, force=False,
                              query_timeout=0.2)
    run_dir = await run.run(args)
    assert not (run_dir / "outputs.jsonl").exists()
    [error] = [json.loads(l) for l in (run_dir / "errors.jsonl").read_text().splitlines()]
    assert error["example_id"] == "q0" and "timed out after 0.2s" in error["error"]


def test_report_profiles_traces_and_averages_replicates(tmp_path):
    from mot.report import by_system, trace_profile

    run_dir = tmp_path / "researchqa__qwen3__r0"
    run_dir.mkdir()
    events = [
        {"kind": "tool_call", "tool": "google_search"},
        {"kind": "tool_call", "tool": "browse_webpage", "refused": "budget"},
        {"kind": "chain_failed", "tool": "browse_webpage"},
    ]
    (run_dir / "traces.jsonl").write_text(
        json.dumps({"example_id": "a", "events": events}) + "\n"
        + json.dumps({"example_id": "b", "events": [{"kind": "tool_call", "tool": "snippet_search"}] * 3}) + "\n"
        + json.dumps({"example_id": "c", "failed": True, "events": []}) + "\n"
    )
    profile = trace_profile(run_dir)
    assert profile["queries"] == 2 and profile["tool_calls_mean"] == 2.0
    assert profile["calls_snippet_search"] == 1.5 and profile["refused_budget"] == 0.5
    assert profile["browse_failed"] == 0.5

    rows = [
        {"run_id": "researchqa__qwen3__r0", "benchmark": "researchqa", "system": "qwen3", "replicate": 0, "coverage": 46.0},
        {"run_id": "researchqa__qwen3__r1", "benchmark": "researchqa", "system": "qwen3", "replicate": 1, "coverage": 48.0},
        {"run_id": "researchqa__qwen3__r0_smoke", "benchmark": "researchqa", "system": "qwen3", "replicate": 0, "coverage": 0.0},
    ]
    [summary] = by_system(rows)
    assert summary["replicates"] == 2 and summary["coverage"] == 47.0 and summary["coverage_sd"] == 1.414


@needs_upstream()
async def test_single_agent_gets_the_harness_answer_style_and_citation_check(fake_backends, monkeypatch):
    """The fair baseline: same long-form instructions and the same citation check as the harness."""
    import conftest
    from mot.systems.single import SingleAgentSystem

    original = conftest.scripted_reply

    def reply(prompt):
        if "Your answer cites ids that are not in the evidence: deadbeef-9" in prompt:
            real = conftest.SNIPPET_ID.findall(prompt)[-1]
            return f'<cite id="{real}">Solar grew 30% in 2024.</cite></answer>'
        out = original(prompt)
        if "research assistant who answers questions" in prompt and out.startswith("<answer>"):
            return out.replace("</answer>", ' <cite id="deadbeef-9">Made up.</cite></answer>')
        return out

    monkeypatch.setattr(conftest, "scripted_reply", reply)
    config = {"model": "drtulu", "tools": {"use_browse_agent": True},
              "answer_styles": {"researchqa": "long_form"}, "citation_check": True}
    system = SingleAgentSystem(config, tool_mode="default")
    state = QueryState(query_id="q", problem="How fast did solar grow?")
    with query_scope(state):
        result = await system("How fast did solar grow?", "researchqa")

    first = fake_backends["llm"][0][1]
    assert "research assistant who answers questions" in first and "write a short paragraph" not in first
    assert result["unknown_ids_first_answer"] == 1 and "deadbeef" not in result["final_response"]
    assert "Solar grew 30% in 2024." in result["final_response"]
    revision = [p for _, p in fake_backends["llm"] if "not in the evidence: deadbeef-9" in p]
    assert len(revision) == 1 and "research assistant who answers questions" in revision[0]


async def test_every_model_call_is_counted_for_the_cost_report(fake_backends, monkeypatch, tmp_path):
    from dr_agent.client import LLMToolClient

    from mot import costs, report
    from mot.systems.harness import MixtureOfToolsSystem
    from test_harness import CONFIG

    method = "_generate_single_response_vllm"
    monkeypatch.setattr(LLMToolClient, method, costs.counted(getattr(LLMToolClient, method)))
    system = MixtureOfToolsSystem(CONFIG, tool_mode="default")
    state = QueryState(query_id="q", problem="How fast did solar grow?", budget_total=10)
    with query_scope(state):
        await system("How fast did solar grow?", "researchqa")
    counted = [e for e in state.tracer.events if e["kind"] == "llm_call"]
    assert len(counted) == len(fake_backends["llm"]) > 3  # orchestrator, specialist, verifier turns
    assert all(e["prompt_chars"] > 0 and e["completion_chars"] > 0 for e in counted)

    (tmp_path / "traces.jsonl").write_text(json.dumps({"example_id": "q", "events": state.tracer.events}) + "\n")
    profile = report.trace_profile(tmp_path)
    assert profile["llm_calls_mean"] == len(counted)
    assert profile["prompt_kchars_mean"] == round(sum(e["prompt_chars"] for e in counted) / 1000, 1)
