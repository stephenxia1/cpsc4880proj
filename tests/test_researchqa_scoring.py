"""ResearchQA scoring with DR Tulu's coverage functions and a stubbed judge."""

import json

import pytest

from mot.benchmarks import get
from mot.env import DR_TULU_AGENT_DIR


def _dev_items():
    try:
        return get("researchqa_dev").load()
    except Exception as e:  # needs valid.json in the Hugging Face cache (tests run offline)
        pytest.skip(f"ResearchQA validation split unavailable offline: {e}")


@pytest.mark.skipif(not (DR_TULU_AGENT_DIR / "evaluation").exists(), reason="third_party/dr-tulu not fetched")
def test_parallel_scoring_drops_only_the_answer_whose_judging_failed(tmp_path, monkeypatch):
    from mot.benchmarks.researchqa import _scorer

    items = _dev_items()
    assert len(items) == 50 and len({i.id for i in items}) == 50
    run_dir = tmp_path / "researchqa_dev__x__r0"
    run_dir.mkdir()
    picked = items[:3]
    with open(run_dir / "outputs.jsonl", "w", encoding="utf-8") as f:
        for item in picked:
            f.write(json.dumps({"example_id": item.id, "final_response": f"answer {item.id}", "original_data": item.original}) + "\n")

    cc, _ = _scorer()
    bad = picked[1].original["orig_id"]

    def fake_batch(prompt, batch, model, item_id):
        assert model == "gpt-4.1-mini-2025-04-14"
        # A malformed label passes upstream's count check, then raises KeyError when scored.
        return ["Completely." if item_id == bad else "Completely"] * len(batch)

    monkeypatch.setattr(cc, "process_batch_with_retry", fake_batch)
    summary = get("researchqa_dev").score(run_dir)
    assert summary["coverage"] == 100.0 and summary["n"] == 3 and summary["n_scored"] == 2
    saved = json.loads((run_dir / "scores" / "researchqa_dev_coverage.json").read_text(encoding="utf-8"))
    assert list(saved["failures"]) == [bad] and "KeyError" in saved["failures"][bad]
