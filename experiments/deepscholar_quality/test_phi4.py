import hashlib
import json

import pytest

from .phi4 import inputs, parse_ratings


def test_labels_and_echoed_lines_variations():
    assert parse_ratings("1. **Completely**\nEchoed question line?\n- Not at all.\nMostly", 3) == [
        "Completely", "Not at all", "Mostly"]


@pytest.mark.parametrize("text,count", [
    ("Completely\nMostly", 1), ("", 1), ("Answer: Completely", 1),
])
def test_reject_wrong_count(text, count):
    with pytest.raises(ValueError):
        parse_ratings(text, count)


def test_inputs_bind_new_case_to_manifest_rubric_and_answer(tmp_path):
    vendor = tmp_path / "vendor/dr-tulu/agent/evaluation/research_qa_eval"
    (vendor / "data").mkdir(parents=True)
    (vendor / "compute_coverage.py").write_text(
        "import json\nfrom types import SimpleNamespace\nlogger = SimpleNamespace(disabled=False)\n"
        "def load_researchqa_data(path):\n"
        "    return [SimpleNamespace(**r) for r in json.load(open(path))]\n"
    )
    rubric = vendor / "data/valid.json"
    rubric.write_text(json.dumps([{"id": "new-case", "rubric": []}]))
    answer = tmp_path / "simple/outputs.jsonl"
    answer.parent.mkdir()
    row = {"original_data": {"orig_id": "new-case"}, "final_response": "Fixture answer"}
    answer.write_text(json.dumps(row) + "\n")
    (tmp_path / "quality-status.json").write_text(json.dumps({
        "original_id": "new-case",
        "scorer_sha256": {"data/valid.json": hashlib.sha256(rubric.read_bytes()).hexdigest()},
        "arms": {"simple": {"answer_sha256": hashlib.sha256(b"Fixture answer").hexdigest()}},
    }))
    assert inputs(tmp_path, ("simple",))[1].id == "new-case"
    row["original_data"]["orig_id"] = "different-case"
    answer.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="Unexpected scoring scope"):
        inputs(tmp_path, ("simple",))
