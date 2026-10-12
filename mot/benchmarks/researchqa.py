"""ResearchQA.

researchqa: the 776-query test_mini subset DR Tulu reports (75.7 coverage for DR-Tulu-8B),
    loaded with DR Tulu's own loader, so queries and ids match the paper's setup.
researchqa_dev: 50 fixed queries from the validation split (no overlap with test), for
    tuning harness prompts without touching the eval set.

Scoring runs the loop body of DR Tulu's compute_coverage (its prompt, retry and score
functions) with the settings its scripts/evaluate.py uses: gpt-4.1-mini-2025-04-14, rubric
batches of 10. Upstream judges one answer at a time and one malformed judge label (a
KeyError) aborts the whole run; we judge answers in parallel threads and drop only the
answer that failed, as upstream does for its own retry failures, and count the drops.
"""

import hashlib
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

from ..env import DR_TULU_AGENT_DIR, judge_suffix
from .base import Benchmark, Item, read_outputs

JUDGE = "gpt-4.1-mini-2025-04-14"  # hardcoded for researchqa in DR Tulu's scripts/evaluate.py
RUBRIC_BATCH = 10  # evaluate_researchqa's batch_size
DEV_SIZE, DEV_SEED = 50, 0


def _scorer():
    """DR Tulu's coverage module and dataset downloader (pinned dataset revision)."""
    if str(DR_TULU_AGENT_DIR) not in sys.path:
        sys.path.insert(0, str(DR_TULU_AGENT_DIR))
    from evaluation.research_qa_eval import compute_coverage
    from evaluation.research_qa_eval.researchqa_loader import download_researchqa_dataset

    return compute_coverage, download_researchqa_dataset


_RATING = re.compile(r"^[\s*_>#-]*(?:\d+[.):]\s*)?[\s*_]*(not at all|barely|moderately|mostly|completely)\b", re.IGNORECASE)


def rating_lines(text: str) -> str:
    """An open judge's reply reduced to the scorer's format, one rating per line. Upstream
    splits on newlines and needs exactly one line per rubric item; phi-4 adds blank or echoed
    lines (16 lines for 8 items), which failed most items. Lines that do not start with a
    rating (after bullets or numbering) are dropped; a clean reply comes through unchanged."""
    ratings = []
    for line in text.strip().splitlines():
        m = _RATING.match(line)
        if m:
            ratings.append(" ".join(w.capitalize() if i == 0 else w.lower() for i, w in enumerate(m.group(1).split())))
    return "\n".join(ratings)


def judge_setup():
    """(model, label, call_gpt or None). By default the official judge through DR Tulu's own
    call_gpt. With MOT_JUDGE_BASE_URL set (scripts/slurm/score_local_judge.sbatch), an open
    model we serve: same prompt and parsing, so only the judge changes, and the label marks
    the score as not comparable to published numbers."""
    base_url = os.environ.get("MOT_JUDGE_BASE_URL")
    if not base_url:
        return JUDGE, JUDGE, None
    import openai

    model = os.environ["MOT_JUDGE_MODEL"]
    client = openai.OpenAI(base_url=base_url, api_key="local")

    def call_gpt(prompt: str, model: str = model) -> str:
        response = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}], temperature=0,
            # Qwen3 thinks first by default; the scorer expects one label per line and nothing else.
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        text = response.choices[0].message.content or ""
        return rating_lines(text.split("</think>")[-1])

    return model, f"local:{model} (dev only, not comparable to published scores)", call_gpt


def _data_file(name: str) -> str:
    _, download = _scorer()
    return download(split=name, output_dir=str(DR_TULU_AGENT_DIR / "evaluation" / "research_qa_eval" / "data"))


class ResearchQA(Benchmark):
    name = "researchqa"

    def __init__(self, split: str = "test_mini"):
        assert split in ("test_mini", "dev")
        self.split = split
        if split == "dev":
            self.name = "researchqa_dev"
        self.rubric_file = "valid.json" if split == "dev" else "test.json"

    def load(self) -> List[Item]:
        if self.split == "dev":
            with open(_data_file("valid.json"), encoding="utf-8") as f:
                rows = random.Random(DEV_SEED).sample(json.load(f), DEV_SIZE)
            # Same fields as DR Tulu's loader produces for the test subset.
            rows = [
                {"id": hashlib.md5(r["query"].encode()).hexdigest(), "orig_id": r["id"], "problem": r["query"]}
                for r in rows
            ]
        else:
            from dr_agent.dataset_utils.load_dataset import load_dataset

            # "final_run" is what DR Tulu's eval script passes: every official-subset query,
            # shuffled with seed 42. Each row keeps orig_id, which the scorer keys on.
            rows = load_dataset({"name": "researchqa", "num_examples": "final_run"})
        return [Item(id=r["id"], problem=r["problem"], dataset_name="researchqa", original=r) for r in rows]

    def score(self, run_dir: Path, retry_failed: bool = False) -> Dict[str, Any]:
        rows = read_outputs(run_dir)
        answers = {r["original_data"]["orig_id"]: r["final_response"] for r in rows}
        cc, _ = _scorer()
        model, judge_label, local_call = judge_setup()
        rubrics = {item.id: item for item in cc.load_researchqa_data(_data_file(self.rubric_file))}

        def judge(orig_id: str):
            """The body of upstream compute_coverage's loop, for one answer."""
            item = rubrics[orig_id]
            rubric_items = [r.rubric_item for r in item.rubric]
            judges = []
            for i in range(0, len(rubric_items), RUBRIC_BATCH):
                batch = rubric_items[i : i + RUBRIC_BATCH]
                scores = cc.process_batch_with_retry(cc.build_prompt(answers[orig_id], batch), batch, model, orig_id)
                judges += [{"rubric": r, "score": s} for r, s in zip(batch, scores)]
            return judges, cc.compute_coverage_score(judges)

        def safe_judge(orig_id: str):
            try:
                return orig_id, *judge(orig_id), None
            except Exception as e:  # upstream skips the answer; so do we, but count it
                return orig_id, None, None, repr(e)

        workers = max(1, int(os.environ.get("MOT_SCORE_WORKERS", 8)))
        results, coverages, failures = {}, [], {}
        upstream_call = cc.call_gpt
        if local_call:
            cc.call_gpt = local_call  # process_batch_with_retry looks it up in the module
        try:
            with ThreadPoolExecutor(workers) as pool:
                for orig_id, judges, coverage, error in pool.map(safe_judge, [i for i in answers if i in rubrics]):
                    if error:
                        failures[orig_id] = error
                    else:
                        results[orig_id] = judges
                        coverages.append(coverage)
        finally:
            cc.call_gpt = upstream_call

        coverage = sum(coverages) / len(coverages) if coverages else None
        scores_dir = run_dir / "scores"
        scores_dir.mkdir(exist_ok=True)
        suffix = judge_suffix() if local_call else ""
        (scores_dir / f"{self.name}_coverage{suffix}.json").write_text(
            json.dumps({"task": self.name, "judge": judge_label, "score": coverage, "num_examples": len(rows),
                        "num_scored": len(coverages), "failures": failures,
                        "per_example_results": results}, indent=2),
            encoding="utf-8",
        )
        return {
            "coverage": None if coverage is None else 100 * coverage,
            "n": len(rows),
            "n_scored": len(coverages),  # upstream averages over these only
            "judge": judge_label,
        }
