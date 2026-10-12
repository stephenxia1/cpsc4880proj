"""Our exports run through the benchmarks' official scorers (no paid judge needed).

DRB II: the official evaluator and aggregator against a local fake judge that scores
deterministically, so the expected total can be computed independently.
DeepScholar-Bench: the official eval's reference_coverage metric (no LLM), when the
DeepScholar environment is available (set MOT_DEEPSCHOLAR_PYTHON to its python).
"""

import csv
import http.server
import json
import os
import socket
import subprocess
import threading
from pathlib import Path

import pytest

from mot.env import DEEPSCHOLAR_DIR, DRB2_DIR


class _FakeJudge(http.server.BaseHTTPRequestHandler):
    """Chat Completions endpoint: score 1 iff the rubric text has an even number of characters."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = body["messages"][0]["content"]
        rubric = json.loads(text.rsplit("<task_and_rubric>", 1)[1].split("</task_and_rubric>")[0])
        results = [{"rubric_item": r, "score": int(len(r) % 2 == 0), "reason": "", "evidence": ""}
                   for r in rubric["rubric_items"]]
        # Indented on purpose: the evaluator's JSON clean-up corrupts single-line JSON.
        content = "```json\n" + json.dumps({"results": results}, ensure_ascii=False, indent=4) + "\n```"
        out = json.dumps({"choices": [{"message": {"content": content}}], "usage": {}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.skipif(not (DRB2_DIR / "run_evaluation.py").exists(), reason="DeepResearch-Bench-II not fetched")
def test_drb2_official_evaluator_and_aggregator_agree_with_us(tmp_path, monkeypatch):
    pytest.importorskip("docx")  # run_evaluation.py imports python-docx
    from mot.benchmarks.drb2 import DeepResearchBench2, _tasks

    port = _free_port()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), _FakeJudge)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENAI_API_URL", f"http://127.0.0.1:{port}/v1/chat/completions")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")

    run_dir = tmp_path / "drb2__probe__r0"
    run_dir.mkdir()
    sources = {"aaaaaaaa-0": {"title": "Some source", "url": "https://example.org/a", "text": "x"}}
    with open(run_dir / "outputs.jsonl", "w", encoding="utf-8") as f:
        for idx in (1, 2):
            f.write(json.dumps({"example_id": f"idx-{idx}", "original_data": {"idx": idx}, "sources": sources,
                                "final_response": 'Finding <cite id="aaaaaaaa-0">from a source</cite>.'}) + "\n")
    try:
        summary = DeepResearchBench2().score(run_dir)
    finally:
        server.shutdown()

    tasks = {t["idx"]: t for t in _tasks()}

    def expected(idx):
        items = {r for dim in tasks[idx]["content"]["rubric"].values() for r in dim}
        return 100 * sum(len(r) % 2 == 0 for r in items) / len(items)

    assert summary["n_judged"] == 2
    assert summary["total"] == pytest.approx((expected(1) + expected(2)) / 2)
    with open(run_dir / "scores" / "drb2_total.csv", encoding="utf-8") as f:
        avg_row = list(csv.DictReader(f))[-1]
    assert 100 * float(avg_row["drb2__probe__r0"]) == pytest.approx(summary["total"], abs=1e-3)


@pytest.mark.skipif(not os.environ.get("MOT_DEEPSCHOLAR_PYTHON"), reason="set MOT_DEEPSCHOLAR_PYTHON to the DeepScholar env's python")
def test_deepscholar_official_reference_coverage_reads_our_export(tmp_path):
    import pandas as pd

    from mot.benchmarks.deepscholar import DeepScholar

    ds = DEEPSCHOLAR_DIR / "dataset"
    row0 = pd.read_csv(ds / "papers_with_related_works.csv").iloc[0]
    cites = pd.read_csv(ds / "important_citations.csv")
    cites = cites[(cites.parent_paper_arxiv_id == row0.arxiv_id) & cites.cited_paper_arxiv_link.notna()]
    sources = {f"abcdef{i:02d}-0": {"title": c.cited_paper_title, "url": c.cited_paper_arxiv_link, "text": "2024-01-01 · X\nAbstract."}
               for i, c in enumerate(cites.itertuples())}
    answer = " ".join(f'Prior work <cite id="{sid}">studied this</cite>.' for sid in sources)
    run_dir = tmp_path / "deepscholar__probe__r0"
    run_dir.mkdir()
    (run_dir / "outputs.jsonl").write_text(json.dumps({"example_id": row0.arxiv_id, "original_data": {"row_index": 0},
                                                       "sources": sources, "final_response": answer}) + "\n")
    DeepScholar().export(run_dir)
    out = tmp_path / "eval"
    subprocess.run(
        [os.environ["MOT_DEEPSCHOLAR_PYTHON"], "-m", "eval.main", "--modes", "deepscholar_base",
         "--input-folder", str(run_dir / "deepscholar" / "input"), "--evals", "reference_coverage",
         "--output-folder", str(out), "--model-name", "gpt-4o-2024-08-06"],
        cwd=DEEPSCHOLAR_DIR, check=True, capture_output=True, env={**os.environ, "OPENAI_API_KEY": "unused"},
    )
    per_paper = pd.read_csv(out / "reference_coverage" / "deepscholar_base.csv")
    assert per_paper["reference_coverage"].tolist() == [1.0]  # every important citation was cited


def test_scorer_shim_keys_caches_and_records_openalex_failures(tmp_path, monkeypatch):
    """The DeepScholar scorer's citation-count lookups get our key, a disk cache and a
    failure log; other URLs pass through untouched."""
    import importlib.util
    import json as _json

    import requests

    from mot.benchmarks.deepscholar import scorer_env

    env = scorer_env(tmp_path / "failures.jsonl")
    assert env["PYTHONPATH"].split(os.pathsep)[0].endswith("scorer_shims")
    monkeypatch.setenv("MOT_OA_SCORER_CACHE", str(tmp_path / "cache.sqlite"))
    monkeypatch.setenv("MOT_OA_SCORER_FAILURES", env["MOT_OA_SCORER_FAILURES"])
    monkeypatch.setenv("OPENALEX_API_KEY", "k")
    calls = []

    class Response:
        def __init__(self, status, body):
            self.status_code, self.text = status, body

        def json(self):
            return _json.loads(self.text)

    def fake_get(url, params=None, timeout=None):
        calls.append((url, params))
        return Response(429 if "budget" in url else 200, '{"results": []}')

    monkeypatch.setattr(requests, "get", fake_get)
    spec = importlib.util.spec_from_file_location("mot_scorer_shim", env["PYTHONPATH"].split(os.pathsep)[0] + "/sitecustomize.py")
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    shimmed = requests.get
    assert shimmed is not fake_get

    url = "https://api.openalex.org/works?search=a title&mailto=x"
    assert shimmed(url, timeout=10).json() == {"results": []}
    assert shimmed(url, timeout=10).json() == {"results": []}  # second time from the cache
    shimmed("https://api.openalex.org/works?search=budget", timeout=10)
    shimmed("https://export.arxiv.org/api/query", timeout=10)
    assert calls == [(url, {"api_key": "k"}), ("https://api.openalex.org/works?search=budget", {"api_key": "k"}),
                     ("https://export.arxiv.org/api/query", None)]
    failed = [_json.loads(l) for l in open(tmp_path / "failures.jsonl", encoding="utf-8")]
    assert failed == [{"url": "https://api.openalex.org/works?search=budget", "error": "HTTP 429"}]
