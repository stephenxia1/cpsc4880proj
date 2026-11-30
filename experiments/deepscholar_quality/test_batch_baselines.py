import json
from pathlib import Path
import sys

import pandas as pd
import pytest

from scripts.prepare_qwen35_benchmarks import build_dsbench, build_rqa_dev, build_rqa_test_mini
from scripts import run_baseline_shard as runner
from experiments.deepscholar_quality.dsbench import ensure_fixed_nuggets


def test_dev_selection_is_fixed_and_does_not_export_rubrics(tmp_path):
    data = [{"id": str(i), "query": "Question " + str(i), "rubric": ["SECRET"]}
            for i in range(70)]
    p = tmp_path / "valid.json"
    p.write_text(json.dumps(data))
    result = build_rqa_dev(p)
    assert len(result) == 50 and result == build_rqa_dev(p)
    assert "SECRET" not in json.dumps(result)
    assert len({r["request"]["original_id"] for r in result}) == 50


def test_test_mini_selects_only_official_ids(tmp_path):
    p, ids = tmp_path / "test.json", tmp_path / "ids.json"
    p.write_text(json.dumps([{"id": str(i), "query": "Question " + str(i),
                             "rubric": ["SECRET"]} for i in range(10)]))
    ids.write_text(json.dumps(["2", "4", "9"]))
    result = build_rqa_test_mini(p, ids)
    assert {r["request"]["original_id"] for r in result} == {"2", "4", "9"}
    assert "SECRET" not in json.dumps(result)


def test_ds_requests_exclude_query_paper_and_related_work(tmp_path):
    p = tmp_path / "ds.csv"
    pd.DataFrame([{"arxiv_id": "2506.00001v1", "published_date": "2025-06-01",
                   "title": "Fixture", "abstract": "Allowed abstract",
                   "related_works_section": "SECRET", "abs_url": "https://arxiv.org/abs/2506.00001",
                   "arxiv_link": "https://arxiv.org/pdf/2506.00001"}]).to_csv(p, index=False)
    result = build_dsbench(p)
    assert "SECRET" not in json.dumps(result)
    assert result[0]["request"]["cutoff"] == "2025-06-01"
    assert len(result[0]["request"]["blocked_urls"]) == 2


def test_nuggets_are_matched_by_paper_id_not_folder_number(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    pd.DataFrame({"arxiv_id": ["A", "B"]}).to_csv(dataset / "papers_with_related_works.csv", index=False)
    for folder, aid in [("0", "B"), ("nested/1", "A")]:
        p = dataset / "gt_nuggets_outputs" / folder
        p.mkdir(parents=True)
        (p / "res.json").write_text(json.dumps({"qid": aid}))
    dest = ensure_fixed_nuggets(dataset, tmp_path / "fixed")
    assert json.loads((dest / "0/res.json").read_text())["qid"] == "A"
    assert json.loads((dest / "1/res.json").read_text())["qid"] == "B"
    assert ensure_fixed_nuggets(dataset, dest) == dest


@pytest.fixture
def shard(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    config = tmp_path / "configs/deepscholar_baseline/qwen35_deepscholar.yaml"
    config.parent.mkdir(parents=True)
    config.write_bytes((root / "configs/deepscholar_baseline/qwen35_deepscholar.yaml").read_bytes())
    suite = tmp_path / "suite"
    suite.mkdir()
    output = suite / "phase"
    manifest = tmp_path / "tasks.json"
    items = [{"case_id": f"q{i}", "request": {"example_id": f"fixture-{i}", "benchmark": "researchqa",
              "prompt": "Fixture", "original_id": f"fixture-{i}"}} for i in range(2)]
    manifest.write_text(json.dumps(items))
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    release = {"output_root": str(suite), "phases": [{"manifest": str(manifest), "name": "phase"}],
               "model_snapshot": {"model": "Qwen/Qwen3.5-122B-A10B"},
               "limits": {"total_model_tokens": 1000000, "context_tokens": 40960,
                          "output_tokens": 4096, "synthesis_reserve_tokens": 25000}}
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "load_release", lambda: (release, snapshot))
    monkeypatch.setattr(runner, "verify_artifact", lambda *a: None)
    monkeypatch.setattr(runner, "load_runtime", lambda *a: None)
    monkeypatch.setattr(runner, "Tokenizer", type("FakeTokenizer", (), {"from_file": staticmethod(lambda *a: None)}))
    monkeypatch.setenv("SLURM_JOB_ID", "fixture")
    monkeypatch.setenv("DS_AUTHORIZE_LIVE", "yes")
    monkeypatch.setattr(sys, "argv", ["runner", "--manifest", str(manifest), "--start", "0", "--end", "2",
                                     "--config", str(config), "--tokenizer", str(snapshot / "tokenizer.json"),
                                     "--output-root", str(output), "--backend", "http://127.0.0.1:1/v1"])
    return output, suite, items


def test_shard_stops_after_first_failure_with_one_million_limit(shard, monkeypatch):
    output, suite, _ = shard
    calls = []
    async def fail(*args, **kwargs):
        calls.append(args)
        assert args[2].total_model_tokens == 1000000
        return {"status": "failed", "error": "fixture"}
    monkeypatch.setattr(runner, "run_guarded", fail)
    assert runner.main() == 1
    assert len(calls) == 1 and not (suite / "STOP").exists()


def test_shard_preserves_partial_directory(shard):
    output, suite, _ = shard
    partial = output / "runs/deepscholar/q0"
    partial.mkdir(parents=True)
    marker = partial / "user-work.txt"
    marker.write_text("preserve")
    with pytest.raises(RuntimeError, match="Partial run preserved"):
        runner.main()
    assert marker.read_text() == "preserve"


def test_reused_expected_failure_continues_but_provider_error_blocks(shard, monkeypatch):
    output, suite, items = shard
    from scripts.baseline_outcomes import expected_failure
    from scripts.baseline_gate import accounted_scores
    run = output / "runs/deepscholar/q0"
    run.mkdir(parents=True)
    outcome = {"status": "failed", "error": "RuntimeError: No sources passed relevance filtering"}
    (run / "request.json").write_text(json.dumps(items[0]["request"]))
    (run / "outcome.json").write_text(json.dumps(outcome))
    (run / "resources.json").write_text('{"fatal":null,"budget_handoff":false}')
    (run / "retrieval-audit.json").write_text('[{"operation":"search","accepted":4}]')
    calls = []
    async def complete(req, *a, **kw):
        calls.append(req.example_id)
        return {"status": "completed"}
    monkeypatch.setattr(runner, "run_guarded", complete)
    assert runner.main() == 0 and calls == ["fixture-1"]
    rows = [{"case_id": "q0", "expected_failure": expected_failure(run, outcome)}, {"case_id": "q1"}]
    (output / "per_question.jsonl").write_text(
        '{"case_id":"q0","status":"generation_failed"}\n{"case_id":"q1","status":"completed"}\n')
    assert accounted_scores(output, "researchqa", {"status":"completed_with_failures"}, rows)
    (output / "per_question.jsonl").write_text(
        '{"case_id":"q0","status":"generation_failed"}\n{"case_id":"q1","status":"judge_failed"}\n')
    assert not accounted_scores(output, "researchqa", {"status":"completed_with_failures"}, rows)
    audit = run / "retrieval-audit.json"
    http = {"operation": "http", "provider": "arxiv", "status": 429, "will_retry": True}
    audit.write_text(json.dumps([http, {"operation": "search", "accepted": 4}]))
    assert expected_failure(run, outcome) is None
    audit.write_text(json.dumps([{**http, "recovered": True}, {"operation": "search", "accepted": 4}]))
    assert expected_failure(run, outcome) == "no_relevant_sources"
    (run / "resources.json").write_text('{"fatal":"Provider unavailable"}')
    assert expected_failure(run, outcome) is None


def test_mistral_judge_omits_chat_template_kwargs(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    from scripts import score_researchqa_batch as batch

    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps([{"case_id": "q0", "request": {"original_id": "id0", "prompt": "Q?"}}]))
    rubric = tmp_path / "r.json"
    rubric.write_text("[]")
    out_root = tmp_path / "out"
    run = out_root / "runs/deepscholar/q0"
    run.mkdir(parents=True)
    (run / "outcome.json").write_text(json.dumps({"status": "completed"}))
    (run / "intro.md").write_text("Answer.")

    seen = []
    def create(**kw):
        seen.append(kw)
        return NS(choices=[NS(message=NS(content="Completely"))])

    model = "mistralai/Mistral-Small-24B-Instruct-2501"
    client = NS(models=NS(list=lambda: NS(data=[NS(id=model)])), chat=NS(completions=NS(create=create)))
    fake_scorer = NS(
        load_researchqa_data=lambda _: [NS(id="id0", query="Q?", rubric=[NS(rubric_item="Item 1")])],
        build_prompt=lambda ans, qs: "prompt",
        compute_coverage_score=lambda js: 1.0,
    )
    monkeypatch.setattr(batch, "load_release", lambda: ({}, None))
    monkeypatch.setattr(batch, "verify_artifact", lambda *a: None)
    monkeypatch.setattr(batch, "load_scorer", lambda *a: fake_scorer)
    monkeypatch.setattr(batch.openai, "OpenAI", lambda **kw: client)
    monkeypatch.setattr(sys, "argv", [
        "score", "--manifest", str(manifest), "--rubric-file", str(rubric),
        "--output-root", str(out_root), "--score-output", str(tmp_path / "score"),
        "--backend", "http://127.0.0.1:1/v1", "--model-name", model,
    ])
    batch.main()
    assert len(seen) == 1
    assert "extra_body" not in seen[0]


@pytest.mark.parametrize("column", ["FIXTURE", "https://example.org/team/project", "fixture label", ""])
def test_native_filter_template_failure_is_task_local(tmp_path, column):
    from scripts.baseline_outcomes import expected_failure

    outcome = {"status": "failed", "error": f"ValueError: Column {column} not found in DataFrame"}
    (tmp_path / "resources.json").write_text('{"fatal":null,"stage":"filter_rank"}')
    (tmp_path / "retrieval-audit.json").write_text('[{"operation":"search","accepted":2}]')
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"prompt": f"Summarize {{{column}}}"}))
    assert expected_failure(tmp_path, outcome) == "native_filter_template_error"
    request.write_text(json.dumps({"prompt": f"Summarize {column}"}))
    assert expected_failure(tmp_path, outcome) is None


def test_unknown_finalized_pipeline_failure_is_task_local(tmp_path):
    from scripts.baseline_outcomes import expected_failure
    outcome = dict(status="failed", architecture="deepscholar", global_budget_enforced=True,
                   retrieval_policy_enforced=True, error="TypeError: unexpected fixture")
    audit = tmp_path / "retrieval-audit.json"
    audit.write_text("[]")
    resources = tmp_path / "resources.json"
    resources.write_text('{"fatal":null,"stage":"synthesis"}')
    assert expected_failure(tmp_path, outcome) == "pipeline_error"
    assert expected_failure(tmp_path, {**outcome, "error": "GuardError: integrity"}) is None
    resources.write_text('{"fatal":"Model dispatch failed","stage":"synthesis"}')
    assert expected_failure(tmp_path, outcome) is None


def test_provider_interruption_is_not_a_model_failure(tmp_path):
    from scripts.baseline_outcomes import expected_failure, provider_interruption
    outcome = {"status": "failed", "error": "GuardError: Provider unavailable: arxiv (429)"}
    (tmp_path / "resources.json").write_text('{"fatal":"Provider unavailable: arxiv (429)"}')
    (tmp_path / "retrieval-audit.json").write_text('[]')
    assert provider_interruption(tmp_path, outcome)
    assert expected_failure(tmp_path, outcome) is None


def test_handled_read_404_does_not_mask_filter_failure(tmp_path):
    from scripts.baseline_outcomes import expected_failure
    outcome = {"status": "failed", "error": "ValueError: Column  not found in DataFrame"}
    (tmp_path / "resources.json").write_text('{"fatal":null,"stage":"filter_rank"}')
    (tmp_path / "request.json").write_text('{"prompt":"Summarize {}"}')
    events = [{"operation": "search", "accepted": 50},
              {"operation": "http", "provider": "arxiv", "status": 404}]
    audit = tmp_path / "retrieval-audit.json"
    audit.write_text(json.dumps(events))
    assert expected_failure(tmp_path, outcome) is None
    audit.write_text(json.dumps(events + [{"operation": "read_fulltext", "format": "pdf_missing"}]))
    assert expected_failure(tmp_path, outcome) == "native_filter_template_error"


def test_shard_continues_after_provider_interruption(shard, monkeypatch):
    _, suite, _ = shard
    calls = []

    async def generate(req, settings, limits, upstream, cache, run, **kwargs):
        calls.append(req.example_id)
        if len(calls) == 1:
            run.mkdir()
            (run / "resources.json").write_text('{"fatal":"Provider unavailable: arxiv (429)"}')
            return {"status": "failed", "error": "GuardError: Provider unavailable: arxiv (429)"}
        return {"status": "completed"}

    monkeypatch.setattr(runner, "run_guarded", generate)
    assert runner.main() == 0
    assert calls == ["fixture-0", "fixture-1"]
    assert not (suite / "STOP").exists()
