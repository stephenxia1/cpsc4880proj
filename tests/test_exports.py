"""Benchmark exports: our outputs rendered into each official scorer's input format."""

import csv
import json

import pytest

from mot.benchmarks.deepscholar import DeepScholar, fixed_nugget_dir
from mot.benchmarks.drb2 import DeepResearchBench2, summarize
from mot.env import DEEPSCHOLAR_DIR


def _write_outputs(run_dir, rows):
    run_dir.mkdir(parents=True)
    with open(run_dir / "outputs.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


SOURCES = {
    "aaaaaaaa-0": {"title": "Investigating Tax Evasion", "url": "https://arxiv.org/abs/2501.18177",
                   "text": "2025-01-30 · A. Author\nWe simulate agents."},
    "bbbbbbbb-0": {"title": "A blog", "url": "https://blog.example.com/post", "text": "Not a paper."},
}


def test_deepscholar_export_writes_arxiv_links_and_paper_csv(tmp_path):
    run_dir = tmp_path / "deepscholar__x__r0"
    _write_outputs(run_dir, [{
        "example_id": "2506.02838v1",
        "final_response": 'Agents simulate tax <cite id="aaaaaaaa-0,bbbbbbbb-0">evasion</cite>. Again <cite id="aaaaaaaa-0">here</cite>.',
        "original_data": {"row_index": 0},
        "sources": SOURCES,
    }])
    stats = DeepScholar().export(run_dir)
    folder = run_dir / "deepscholar" / "input" / "0"
    intro = (folder / "intro.md").read_text(encoding="utf-8")
    assert intro.strip() == ("Agents simulate tax evasion [1](https://arxiv.org/abs/2501.18177). "
                             "Again here [1](https://arxiv.org/abs/2501.18177).")
    with open(folder / "paper.csv", encoding="utf-8") as f:
        [paper] = list(csv.DictReader(f))
    assert paper == {"id": "2501.18177", "title": "Investigating Tax Evasion", "snippet": "We simulate agents."}
    assert stats["non_arxiv_ids"] == 1 and stats["with_citations"] == 1


def test_drb2_export_numbers_citations_and_lists_references(tmp_path):
    run_dir = tmp_path / "drb2__mot_qwen3__r0"
    _write_outputs(run_dir, [{
        "example_id": "idx-7",
        "final_response": '# Report\n\nFinding one <cite id="bbbbbbbb-0">is true</cite>.',
        "original_data": {"idx": 7},
        "sources": SOURCES,
    }])
    root = DeepResearchBench2().export(run_dir)
    report = (root / "drb2__mot_qwen3__r0" / "idx-7.md").read_text(encoding="utf-8")
    assert "Finding one is true [1]." in report
    assert report.rstrip().endswith("1. A blog. https://blog.example.com/post")


def test_drb2_summary_matches_aggregator_definition(tmp_path):
    path = tmp_path / "result.jsonl"
    lines = [
        {"idx": 1, "result": {"scores": {"info_recall": {"a": {"score": 1}, "b": {"score": 0}},
                                         "analysis": {"c": {"score": 1}}, "presentation": {"d": {"score": -1}}}}},
        {"idx": 2, "result": {"error": "judge failed"}},
    ]
    path.write_text("\n".join(json.dumps(l) for l in lines))
    tasks = [{"idx": 1, "language": "zh"}, {"idx": 2, "language": "en"}]
    s = summarize(path, tasks)
    assert s["total"] == 50.0 and s["info_recall"] == 50.0 and s["blocked_rate"] == 25.0
    assert s["n_judged"] == 1 and s["total_zh"] == 50.0 and s["total_en"] is None


@pytest.mark.skipif(not (DEEPSCHOLAR_DIR / "dataset").exists(), reason="deepscholar-bench not fetched")
def test_fixed_nuggets_match_each_row(tmp_path):
    import pandas as pd

    dest = fixed_nugget_dir(tmp_path / "nuggets")
    ids = pd.read_csv(DEEPSCHOLAR_DIR / "dataset" / "papers_with_related_works.csv")["arxiv_id"]
    for row, aid in enumerate(ids):
        assert json.loads((dest / str(row) / "res.json").read_text(encoding="utf-8"))["qid"] == aid


def test_deepscholar_scoring_one_metric_keeps_the_others(tmp_path, monkeypatch):
    """A document-importance-only rescore once erased reference coverage from summary.json."""
    import json

    from mot.benchmarks import deepscholar as ds

    run_dir = tmp_path / "deepscholar__x__r0"
    _write_outputs(run_dir, [{"example_id": "2506.02838v1", "final_response": "No citations.",
                              "original_data": {"row_index": 0}, "sources": {}}])
    (run_dir / "scores").mkdir()
    (run_dir / "scores" / "summary.json").write_text(json.dumps({"reference_coverage": 0.05, "document_importance": None}))
    monkeypatch.setattr(ds, "run_checked", lambda *a, **k: None)
    monkeypatch.setattr(ds, "fixed_nugget_dir", lambda path: tmp_path)
    monkeypatch.setattr(ds, "_metric_mean", lambda path, metric, n_papers: {"document_importance": 0.2}.get(metric))
    monkeypatch.setenv("MOT_DEEPSCHOLAR_METRICS", "document_importance")
    summary = DeepScholar().score(run_dir)
    assert summary["document_importance"] == 0.2 and summary["reference_coverage"] == 0.05
    assert summary["carried_over"] == ["reference_coverage"]
