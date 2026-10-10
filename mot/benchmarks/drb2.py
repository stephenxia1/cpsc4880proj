"""DeepResearch Bench II: 132 report tasks (66 English, 66 Chinese) scored against expert rubrics.

Each task names a source article the agent must not read. The benchmark enforces this only
through the prompt; we also enforce it in the tools (URLs and title), and block the
benchmark's own pages, which contain rubrics and other systems' reports.
"""

import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

from ..citations import render
from ..env import DRB2_DIR
from ..policy import ToolPolicy
from .base import Benchmark, Item, read_outputs, run_checked, source_lookup

ALWAYS_BLOCKED = [
    "github.com/imlrz/DeepResearch-Bench-II",
    "github.com/SawyerCooper/DeepResearchBench2",
    "huggingface.co/datasets/muset-ai/DeepResearch-Bench-II-Dataset",
    "arxiv.org/abs/2601.08536",
    "agentresearchlab.com",
    "agentresearchlab.org",
    "mercor.com/apex/oss-benchmarks",
]
JUDGE = "gpt-5.5 (reasoning_effort=medium, the repo default)"


def _tasks() -> List[Dict[str, Any]]:
    with open(DRB2_DIR / "tasks_and_rubrics.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _model_dir_name(run_dir: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", run_dir.name)


class DeepResearchBench2(Benchmark):
    name = "drb2"

    def load(self) -> List[Item]:
        items = []
        for task in _tasks():
            blocked = task["content"].get("blocked") or {}  # idx 124 has none
            items.append(
                Item(
                    id=f"idx-{task['idx']}",
                    # The prompt verbatim; it already states the blocked-source rule. Never
                    # pass task["content"], which holds the rubrics.
                    problem=task["prompt"],
                    # DR Tulu's setting for the original DeepResearch Bench (short_form).
                    dataset_name="deep_research_bench",
                    policy=ToolPolicy.build(
                        blocked_urls=list(blocked.get("urls") or []) + ALWAYS_BLOCKED,
                        blocked_titles=[blocked["title"]] if blocked.get("title") else [],
                    ),
                    original={k: task[k] for k in ("idx", "language", "theme", "description")},
                )
            )
        return items

    def export(self, run_dir: Path, only: List[int] = None) -> Path:
        """Write report/<model>/idx-<idx>.md with numbered citations and a reference list."""
        report_root = run_dir / "drb2" / "report"
        model_dir = report_root / _model_dir_name(run_dir)
        if report_root.exists():
            shutil.rmtree(report_root)
        model_dir.mkdir(parents=True)
        for row in read_outputs(run_dir):
            idx = row["original_data"]["idx"]
            if only is not None and idx not in only:
                continue
            body, refs, _ = render(row["final_response"], source_lookup(row), marker=lambda n, s: f"[{n}]")
            if refs:
                body += "\n\n## References\n\n" + "\n".join(
                    f"{r['n']}. {r['title'] or 'Untitled'}" + (f". {r['url']}" if r["url"] else "") for r in refs
                )
            (model_dir / f"idx-{idx}.md").write_text(body + "\n", encoding="utf-8")
        return report_root

    def score(self, run_dir: Path, retry_failed: bool = False) -> Dict[str, Any]:
        scores_dir = (run_dir / "scores").resolve()
        scores_dir.mkdir(exist_ok=True)
        result_path = scores_dir / "drb2_result.jsonl"
        only = None
        if retry_failed and result_path.exists():
            done = {r["idx"] for r in _read_jsonl(result_path) if "error" not in r.get("result", {})}
            only = [r["original_data"]["idx"] for r in read_outputs(run_dir) if r["original_data"]["idx"] not in done]
            print(f"Re-judging {len(only)} tasks without a valid result")
        elif result_path.exists():
            result_path.unlink()  # the scorer appends, so a fresh scoring run starts clean
        report_root = self.export(run_dir, only)
        tasks_file = (DRB2_DIR / "tasks_and_rubrics.jsonl").resolve()
        python = os.environ.get("MOT_DRB2_PYTHON", sys.executable)
        run_checked(
            [python, "run_evaluation.py", "--pdf_dir", report_root.resolve(), "--out_jsonl", result_path,
             "--tasks_jsonl", tasks_file, "--log_file", scores_dir / "drb2_eval.log"],
            DRB2_DIR, scores_dir / "drb2.log",
        )
        run_checked(
            [python, "aggregate_scores.py", "--input", result_path, "--output-prefix", scores_dir / "drb2",
             "--tasks-file", tasks_file],
            DRB2_DIR, scores_dir / "drb2.log",
        )
        return {**summarize(result_path, _tasks()), "judge": JUDGE}


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize(result_path: Path, tasks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Same per-task scores as aggregate_scores.py (share of rubric items scored 1),
    averaged over judged tasks, with the count so a partial run is not mistaken for a full one.
    """
    language = {t["idx"]: t["language"] for t in tasks}
    per_task: Dict[int, Dict[str, float]] = {}
    for line in _read_jsonl(result_path):
        scores = (line.get("result") or {}).get("scores")
        if not scores:
            continue
        flat = [v["score"] for dim in scores.values() for v in dim.values()]
        task = {"total": sum(s == 1 for s in flat) / len(flat), "blocked_rate": sum(s == -1 for s in flat) / len(flat)}
        for dim, items in scores.items():
            task[dim] = sum(v["score"] == 1 for v in items.values()) / max(len(items), 1)
        per_task[line["idx"]] = task  # a re-judged task replaces its earlier result

    def mean(key: str, lang: str = None) -> float:
        values = [s[key] for i, s in per_task.items() if key in s and (lang is None or language.get(i) == lang)]
        return 100 * sum(values) / len(values) if values else None

    return {
        "total": mean("total"),
        "info_recall": mean("info_recall"),
        "analysis": mean("analysis"),
        "presentation": mean("presentation"),
        "blocked_rate": mean("blocked_rate"),
        "total_en": mean("total", "en"),
        "total_zh": mean("total", "zh"),
        "n_judged": len(per_task),
        "n_tasks": len(tasks),
    }
