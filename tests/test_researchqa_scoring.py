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


@pytest.mark.skipif(not (DR_TULU_AGENT_DIR / "evaluation").exists(), reason="third_party/dr-tulu not fetched")
def test_local_judge_uses_upstream_prompt_and_parsing_without_thinking(tmp_path, monkeypatch):
    """The open-model dev judge: DR Tulu's prompt and label parsing, thinking switched off,
    and a label that says the score is not comparable."""
    import openai

    from mot.benchmarks.researchqa import _scorer

    items = _dev_items()[:2]
    run_dir = tmp_path / "researchqa_dev__x__r0"
    run_dir.mkdir()
    with open(run_dir / "outputs.jsonl", "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps({"example_id": item.id, "final_response": "an answer", "original_data": item.original}) + "\n")
    requests = []

    class FakeCompletions:
        def create(self, model, messages, temperature, extra_body):
            requests.append((model, extra_body))
            prompt = messages[0]["content"]
            n = len(prompt.split("Questions:\n")[1].split("\n\nOutput:")[0].split("\n"))
            content = "<think>\n\n</think>\n\n" + "\n".join(["Mostly"] * n)  # Qwen3's empty think block
            message = type("M", (), {"content": content})
            return type("R", (), {"choices": [type("C", (), {"message": message})]})

    class FakeClient:
        def __init__(self, base_url, api_key):
            self.chat = type("Chat", (), {"completions": FakeCompletions()})

    monkeypatch.setattr(openai, "OpenAI", FakeClient)
    monkeypatch.setenv("MOT_JUDGE_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("MOT_JUDGE_MODEL", "Qwen/Qwen3-8B")
    summary = get("researchqa_dev").score(run_dir)

    assert summary["coverage"] == 75.0 and summary["n_scored"] == 2  # "Mostly" = (4-1)/4
    assert "not comparable" in summary["judge"]
    assert all(m == "Qwen/Qwen3-8B" and e == {"chat_template_kwargs": {"enable_thinking": False}} for m, e in requests)
    assert (run_dir / "scores" / "researchqa_dev_coverage_local.json").exists()
    cc, _ = _scorer()
    assert cc.call_gpt.__module__ == cc.__name__  # upstream's judge call restored afterwards

    # A tagged second judge writes beside the first judge's scores, not over them.
    monkeypatch.setenv("MOT_JUDGE_TAG", "phi4")
    get("researchqa_dev").score(run_dir)
    assert {p.name for p in (run_dir / "scores").iterdir()} == {
        "researchqa_dev_coverage_local.json", "researchqa_dev_coverage_local_phi4.json"}


def test_open_judge_reply_is_reduced_to_one_rating_per_line():
    from mot.benchmarks.researchqa import rating_lines

    clean = "Mostly\nNot at all\nCompletely"
    assert rating_lines(clean) == clean
    # phi-4 style: blank lines, numbering, bold and echoed questions around the ratings
    noisy = "1. **Mostly**\n\nDoes the response cite X?\n2. not at all - nothing on X\n\n- Completely."
    assert rating_lines(noisy) == "Mostly\nNot at all\nCompletely"
