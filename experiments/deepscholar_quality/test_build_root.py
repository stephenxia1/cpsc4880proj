"""Judge root assembly and a judge pass over arbitrary arms, against a loopback stub."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading

import pytest

from .build_root import build
from .phi4 import ORIGINAL_ID, judge

ROOT = Path(__file__).resolve().parents[2]
SCORER = ROOT / "third_party/dr-tulu/agent/evaluation/research_qa_eval"
pytestmark = pytest.mark.skipif(not (SCORER / "compute_coverage.py").exists(),
                                reason="pinned DR Tulu scorer not fetched")


def write_inputs(tmp_path, arms):
    rubric = tmp_path / "valid.json"
    rubric.write_text(json.dumps([
        {"id": "other", "general_domain": "x", "subdomain": "x", "field": "x", "query": "q",
         "date": "2025", "rubric": [{"rubric_item": "unrelated", "type": "x"}]},
        {"id": ORIGINAL_ID, "general_domain": "x", "subdomain": "x", "field": "x", "query": "q",
         "date": "2025", "rubric": [{"rubric_item": f"OPAQUE_ITEM_{i}", "type": "x"} for i in range(3)]},
    ]))
    exports = []
    for arm in arms:
        folder = tmp_path / f"export-{arm}"
        folder.mkdir()
        (folder / "outputs.jsonl").write_text(json.dumps({
            "example_id": "fixture", "final_response": f"OPAQUE_ANSWER_{arm}",
            "original_data": {"orig_id": ORIGINAL_ID}, "sources": {}}) + "\n")
        exports.append((arm, folder))
    return rubric, exports


def test_root_binds_scorer_rubric_and_answers(tmp_path):
    rubric, exports = write_inputs(tmp_path, ["mot", "mot_hop_d2"])
    status = build(SCORER, rubric, exports, tmp_path / "root")
    assert status["arm_order"] == ["mot", "mot_hop_d2"]
    rows = json.loads((tmp_path / "root/vendor/dr-tulu/agent/evaluation/research_qa_eval/data/valid.json").read_text())
    assert [r["id"] for r in rows] == [ORIGINAL_ID]
    assert status["rubric_matches_recorded_runs"] is False  # synthetic rubric
    with pytest.raises(ValueError, match="repeated"):
        build(SCORER, rubric, exports + exports[:1], tmp_path / "root2")


class Stub(BaseHTTPRequestHandler):
    calls = []

    def log_message(self, *args):
        pass

    def _send(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send({"object": "list", "data": [{"id": "microsoft/phi-4", "object": "model"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        Stub.calls.append(body)
        # An echoed line and numbering, as phi-4 writes; rating_lines() reduces them.
        text = "Here are the ratings:\n1. Completely\n2. Mostly\n3. Barely"
        self._send({"id": "x", "object": "chat.completion", "created": 1, "model": body["model"],
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": text}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})


def test_judge_scores_every_arm_in_the_root(tmp_path, monkeypatch):
    rubric, exports = write_inputs(tmp_path, ["deepscholar", "mot_hop_d1", "mot_hop_d3"])
    build(SCORER, rubric, exports, tmp_path / "root")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        judge(tmp_path / "root", f"http://127.0.0.1:{server.server_port}/v1", tmp_path / "out")
    finally:
        server.shutdown()
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["status"] == "completed"
    assert list(summary["arms"]) == ["deepscholar", "mot_hop_d1", "mot_hop_d3"]
    assert summary["protocol"]["arms"] == ["deepscholar", "mot_hop_d1", "mot_hop_d3"]
    # Completely=1, Mostly=0.75, Barely=0.25 under the official score map: 2/3 coverage.
    assert all(abs(a["coverage_percent"] - 100 * 2 / 3) < 1e-9 for a in summary["arms"].values())
    assert len(Stub.calls) == 3


def test_root_and_judge_work_for_another_question(tmp_path):
    rubric = tmp_path / "valid.json"
    rubric.write_text(json.dumps([
        {"id": ORIGINAL_ID, "general_domain": "x", "subdomain": "x", "field": "x", "query": "q",
         "date": "2025", "rubric": [{"rubric_item": "battery", "type": "x"}]},
        {"id": "other-question", "general_domain": "x", "subdomain": "x", "field": "x", "query": "q2",
         "date": "2025", "rubric": [{"rubric_item": f"OPAQUE_ITEM_{i}", "type": "x"} for i in range(3)]},
    ]))
    folder = tmp_path / "export-mot"
    folder.mkdir()
    (folder / "outputs.jsonl").write_text(json.dumps({
        "example_id": "fixture", "final_response": "OPAQUE_ANSWER",
        "original_data": {"orig_id": "other-question"}, "sources": {}}) + "\n")
    status = build(SCORER, rubric, [("mot", folder)], tmp_path / "root", original_id="other-question")
    assert status["original_id"] == "other-question" and status["rubric_matches_recorded_runs"] is None
    with pytest.raises(ValueError, match="approved question"):
        build(SCORER, rubric, [("mot", folder)], tmp_path / "root2")  # default id: the battery question
    server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        judge(tmp_path / "root", f"http://127.0.0.1:{server.server_port}/v1", tmp_path / "out")
    finally:
        server.shutdown()
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["status"] == "completed" and summary["protocol"]["original_id"] == "other-question"
    assert summary["arms"]["mot"]["rubric_items"] == 3
