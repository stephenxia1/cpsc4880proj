"""10-question DeepScholar-Bench batch generation and multi-judge evaluation."""
import argparse
import ast
import asyncio
from dataclasses import replace
import glob
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import sys

import pandas as pd
import yaml

from experiments.deepscholar_baseline.budget import MatchedLimits
from experiments.deepscholar_baseline.environment import QWEN_TOKENIZER_SHA256
from experiments.deepscholar_baseline.exports import export
from experiments.deepscholar_baseline.integration import Request, Settings, _write_json
from experiments.deepscholar_baseline.launch import ROOT, sha
from experiments.deepscholar_baseline.runtime import load_runtime, run_guarded
from mot.policy import arxiv_id

ARMS = ("deepscholar", "simple", "mot", "mot_no_specialization")
QUERY_TEMPLATE = (
    "Your task is to write a Related Works section for an academic paper given the paper's "
    "abstract. Only include references from arXiv that are published before {cutoff_date}. "
    "Provide in-line citations in the Related Works section for every sentence or claim "
    "referring to a source using the source's citation number in brackets "
    "(e.g., description of source [3]. Further details [6][7][8][9][10].) Each in-line "
    "citation must consist of a single reference number within a pair of brackets. Do not "
    "include a separate reference list at the end and do not use any other citation format. "
    "Do not exceed 600 words for the related works section. "
    "Here is the paper abstract: {abstract}"
)
EVAL_METRICS = (
    "reference_coverage",
    "document_importance",
    "organization",
    "nugget_coverage",
    "cite_p",
    "claim_coverage",
    "coverage_relevance_rate",
)


def build_requests(dataset_csv: Path, count: int = 10) -> list[Request]:
    df = pd.read_csv(dataset_csv).head(count)
    requests = []
    for row_index, row in df.iterrows():
        aid = str(row["arxiv_id"]).strip()
        cutoff = str(row["published_date"]).strip()[:10]
        title = str(row["title"]).strip()
        abstract = str(row["abstract"]).strip()
        blocked_urls = []
        for col in ("abs_url", "arxiv_link"):
            val = str(row.get(col, "")).strip()
            if val and val.lower() != "nan":
                blocked_urls.append(val)
        blocked_urls.extend([
            f"https://arxiv.org/abs/{aid}",
            f"http://arxiv.org/abs/{aid}",
        ])
        requests.append(
            Request(
                example_id=aid,
                benchmark="deepscholar",
                prompt=QUERY_TEMPLATE.format(cutoff_date=cutoff, abstract=abstract),
                cutoff=cutoff,
                row_index=int(row_index),
                blocked_urls=tuple(dict.fromkeys(blocked_urls)),
                blocked_titles=(title,),
            )
        )
    return requests


def summarize_generation(output_root: Path, count: int, model_name: str = "Qwen/Qwen3-8B") -> dict:
    summary = {"model_name": model_name, "count": count, "arms": {}}
    for arm in ARMS:
        arm_runs = []
        for idx in range(count):
            run_dir = output_root / "runs" / arm / f"q-{idx}"
            if not (run_dir / "outcome.json").exists():
                continue
            outcome = json.loads((run_dir / "outcome.json").read_text())
            resources = json.loads((run_dir / "resources.json").read_text())
            metrics = json.loads((run_dir / "profile-metrics.json").read_text())
            entry = {
                "row_index": idx,
                "example_id": outcome["example_id"],
                "status": outcome["status"],
                "error": outcome.get("error"),
                "final_sources": outcome["source_count"],
                "model_calls": resources["model_calls"],
                "total_tokens": resources["reported_tokens"],
                "pipeline_seconds": metrics["pipeline_elapsed_seconds"],
            }
            if outcome["status"] == "completed" and (run_dir / "intro.md").exists():
                answer = (run_dir / "intro.md").read_text()
                sources = json.loads((run_dir / "sources.json").read_text())
                pool = json.loads((run_dir / "comparison-source-pool.RESTRICTED.json").read_text())
                urls = re.findall(r"https?://[^\s)\]>]+", answer)
                cited = {arxiv_id(u) for u in urls if arxiv_id(u)}
                final_ids = {arxiv_id(s["url"]) for s in sources}
                entry.update({
                    "acquired_sources": len(pool),
                    "word_count": len(answer.split()),
                    "explicit_url_citations": len(urls),
                    "unique_cited_arxiv_ids": len(cited),
                    "uncited_outside_final": len(cited - final_ids),
                })
            arm_runs.append(entry)
        completed = [r for r in arm_runs if r["status"] == "completed"]
        summary["arms"][arm] = {
            "completed_count": len(completed),
            "failed_count": len(arm_runs) - len(completed),
            "mean_total_tokens": statistics.mean(r["total_tokens"] for r in completed) if completed else None,
            "mean_model_calls": statistics.mean(r["model_calls"] for r in completed) if completed else None,
            "mean_pipeline_seconds": statistics.mean(r["pipeline_seconds"] for r in completed) if completed else None,
            "mean_acquired_sources": statistics.mean(r["acquired_sources"] for r in completed) if completed else None,
            "mean_final_sources": statistics.mean(r["final_sources"] for r in completed) if completed else None,
            "mean_word_count": statistics.mean(r["word_count"] for r in completed) if completed else None,
            "mean_explicit_citations": statistics.mean(r["explicit_url_citations"] for r in completed) if completed else None,
            "mean_unique_cited_papers": statistics.mean(r["unique_cited_arxiv_ids"] for r in completed) if completed else None,
            "total_uncited_outside_final": sum(r.get("uncited_outside_final", 0) for r in completed),
            "questions": arm_runs,
        }
    _write_json(output_root / "generation-summary.json", summary)
    return summary


def failed_mot_targets(previous_root: Path, count: int) -> set[tuple[str, int]]:
    """Select only failed custom-arm reports; never retry either control."""
    targets = set()
    for arm in ("mot", "mot_no_specialization"):
        for idx in range(count):
            path = previous_root / "runs" / arm / f"q-{idx}" / "outcome.json"
            if path.exists() and json.loads(path.read_text()).get("status") == "failed":
                targets.add((arm, idx))
    if not targets:
        raise ValueError("No failed MoT/ablation reports found")
    return targets


def run_generate(args):
    from tokenizers import Tokenizer
    if sha(args.tokenizer) != QWEN_TOKENIZER_SHA256:
        raise RuntimeError("Tokenizer SHA mismatch")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    load_runtime(ROOT / "third_party/deepscholar-bench", ROOT / ".cache/deepscholar-overlays")
    requests = build_requests(args.dataset_dir / "papers_with_related_works.csv", args.count)
    limits = MatchedLimits(total_model_tokens=1000000, context_tokens=40960,
                           output_tokens=4096, synthesis_reserve_tokens=25000)
    retry_from = getattr(args, "retry_failed_from", None)
    targets = failed_mot_targets(retry_from, args.count) if retry_from else None
    if retry_from and args.output_root.exists():
        raise ValueError("Failed-report reruns require a fresh output directory")
    args.output_root.mkdir(parents=True, exist_ok=True)
    if retry_from:
        _write_json(args.output_root / "rerun-manifest.json", {
            "previous_root": str(retry_from.resolve()),
            "targets": [{"arm": arm, "row_index": idx} for arm, idx in sorted(targets)],
            "total_model_tokens": limits.total_model_tokens,
            "comparison_sha256": sha(ROOT / "experiments/deepscholar_baseline/comparison.py"),
        })

    for req in requests:
        for arm in ARMS:
            if targets is not None and (arm, req.row_index) not in targets:
                continue
            run_dir = args.output_root / "runs" / arm / f"q-{req.row_index}"
            export_stage = args.output_root / "exports_tmp" / arm / f"q-{req.row_index}"
            final_input_dir = args.output_root / "deepscholar_input" / arm / str(req.row_index)
            if (run_dir / "outcome.json").exists():
                prev = json.loads((run_dir / "outcome.json").read_text())
                if prev.get("status") == "completed" and (final_input_dir / "intro.md").exists():
                    continue
                shutil.rmtree(run_dir, ignore_errors=True)
            shutil.rmtree(export_stage, ignore_errors=True)
            shutil.rmtree(final_input_dir, ignore_errors=True)

            cfg_path = ROOT / f"configs/deepscholar_baseline/matched_{arm}.yaml"
            settings = replace(
                Settings(**yaml.safe_load(cfg_path.read_text())),
                model=f"openai/{args.model_name}",
                api_base=args.backend,
            )
            outcome = asyncio.run(
                run_guarded(
                    req, settings, limits,
                    ROOT / "third_party/deepscholar-bench",
                    ROOT / ".cache/deepscholar-overlays",
                    run_dir, tokenizer=tokenizer, model_key="local",
                    profile=False,
                )
            )
            if outcome["status"] == "completed":
                export(run_dir, export_stage)
                src_folder = export_stage / "deepscholar" / "input" / str(req.row_index)
                final_input_dir.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src_folder, final_input_dir)
                shutil.rmtree(export_stage, ignore_errors=True)
            summarize_generation(args.output_root, args.count, args.model_name)

    summary = summarize_generation(args.output_root, args.count, args.model_name)
    print(json.dumps(summary, indent=2))


def ensure_fixed_nuggets(dataset_dir: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _ensure_fixed_nuggets(dataset_dir, dest)


def _ensure_fixed_nuggets(dataset_dir: Path, dest: Path) -> Path:
    by_qid = {}
    for path in glob.glob(str(dataset_dir / "gt_nuggets_outputs" / "**" / "res.json"), recursive=True):
        with open(path, encoding="utf-8") as f:
            by_qid.setdefault(json.load(f)["qid"], path)
    df = pd.read_csv(dataset_dir / "papers_with_related_works.csv")
    for row_idx, aid in enumerate(df["arxiv_id"]):
        if aid not in by_qid:
            raise ValueError("Missing ground-truth nugget ID")
        target = dest / str(row_idx) / "res.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if json.loads(target.read_text())["qid"] != aid:
                raise ValueError("Existing nugget ID mismatch; preserve file")
        else:
            shutil.copy2(by_qid[aid], target)
    return dest


def run_score(args):
    from .judge_resilience import json_judge_retries
    args.score_output.mkdir(parents=True, exist_ok=False)
    context = {}
    def record(event):
        with (args.score_output / "judge-validation.jsonl").open("a") as stream:
            stream.write(json.dumps({**context, **event}) + "\n")
    with json_judge_retries(record):
        return _run_score(args, context)


def _run_score(args, context):
    from .judge_resilience import EvaluationFailure, evaluate_cell, metric_totals, save_checkpoint
    eval_root = args.eval_repo / "eval"
    nuggetizer_src = eval_root / "nuggetizer" / "src"
    for p in (str(args.eval_repo), str(eval_root), str(nuggetizer_src)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import lotus
    from lotus.models import LM
    import eval.utils as eval_utils
    from eval.parsers import get_parser, ParserType
    from eval.evaluator.enum import EvaluationFunction
    from nuggetizer.core.llm import LLMHandler

    # Use local document metadata; malformed judge responses are retried by our
    # scoped LOTUS adapter, and exhausted retries become explicit failed cells.
    import eval.evaluator.coverage_relevance_rate as crr_mod
    from eval.prompts.citation_relevance_judge_instruction import (
        citation_relevance_judge_instruction,
        CitationRelevanceResponse,
    )

    def safe_crr_calculate(self, parser):
        system_prompt = "You are an intelligent, rigorous, and fair evaluator of scholarly relevance."
        judge_instruction = citation_relevance_judge_instruction.format(
            paper_title=eval_utils.escape_braces(parser.s_map_groundtruth["title"]),
            paper_abstract=eval_utils.escape_braces(parser.s_map_groundtruth["abstract"]),
            paper_related_work=eval_utils.escape_braces(
                parser.s_map_groundtruth["related_works_section"]
            ),
            ref_title="{title}",
            ref_abstract="{sent}",
        )
        df = pd.DataFrame(parser.docs).drop_duplicates(subset=["title"])
        if df.empty:
            return 0.0
        df = df.dropna(subset=["title", "sent"])
        if df.empty:
            return 0.0
        df = df.llm_as_judge(
            judge_instruction=judge_instruction,
            system_prompt=system_prompt,
            n_trials=2,
            response_format=CitationRelevanceResponse,
        )
        df["graded_rel"] = df["_judge_1"].map(lambda x: x.score)
        return float(df["graded_rel"].mean())

    crr_mod.CoverageRelevanceRateEvaluator._calculate = safe_crr_calculate

    import eval.evaluator.organization as org_mod
    from eval.prompts.organization_judge_instruction import (
        organization_judge_instruction,
        OrganizationResponse,
    )

    def safe_org_calculate(self, parsers):
        system_prompt = (
            "You are an intelligent, rigorous, and fair evaluator of scholarly writing "
            "quality and relevance."
        )
        infos = [p.get_folder_info(include_related_works_section=True) for p in parsers]
        df = pd.DataFrame(infos).rename(
            columns={
                "generated_related_works_section": "related_work_a",
                "related_works_section": "related_work_b",
            }
        )
        for col in ("paper_title", "paper_abstract", "related_work_a", "related_work_b"):
            df[col] = df[col].map(lambda x: eval_utils.escape_braces(str(x or "")))
        ab = df.llm_as_judge(
            judge_instruction=organization_judge_instruction,
            system_prompt=system_prompt,
            n_trials=1,
            response_format=OrganizationResponse,
        )
        ba = df.rename(
            columns={"related_work_a": "related_work_b", "related_work_b": "related_work_a"}
        ).llm_as_judge(
            judge_instruction=organization_judge_instruction,
            system_prompt=system_prompt,
            n_trials=1,
            response_format=OrganizationResponse,
        )
        df["organization_v1"] = ab["_judge_0"].map(
            lambda x: 1 if str(getattr(x, "decision", "")).strip().upper() == "A" else 0
        )
        df["organization_v2"] = ba["_judge_0"].map(
            lambda x: 1 if str(getattr(x, "decision", "")).strip().upper() == "B" else 0
        )
        df[self.evaluation_function.value] = (
            df["organization_v1"] + df["organization_v2"]
        ) / 2.0
        return df

    org_mod.OrganizationEvaluator.calculate = safe_org_calculate

    # Make Nuggetizer resilient to markdown/prose around Python list outputs and
    # cap retries to 3 instead of 500.
    orig_run = LLMHandler.run

    def patched_run(self, messages, temperature=0):
        resp, toks = orig_run(self, messages, temperature=temperature)
        if resp:
            m = re.search(r"\[[^\]]*\]", resp, re.S)
            if m:
                try:
                    ast.literal_eval(m.group(0))
                    return m.group(0), toks
                except Exception:
                    pass
        return resp, toks

    LLMHandler.run = patched_run

    import nuggetizer.models.nuggetizer as nug_mod
    orig_assign = nug_mod.Nuggetizer.assign
    nugget_errors = []

    def bounded_assign(self, query, context, nuggets):
        # Replace 500-retry loop with 3-retry loop by temporarily wrapping assigner_llm.run
        calls = {}
        base_run = self.assigner_llm.run
        original_model = self.assigner_llm.model

        def limited_run(prompt, temperature=0.0):
            key = json.dumps(prompt, sort_keys=True)
            calls[key] = calls.get(key, 0) + 1
            if calls[key] > 3:
                raise EvaluationFailure("Nugget assignment retries exhausted")
            return base_run(prompt, temperature=temperature)

        self.assigner_llm.run = limited_run
        # Nuggetizer uses the OpenAI client directly, not LiteLLM's provider alias.
        self.assigner_llm.model = args.model_name
        try:
            result = orig_assign(self, query, context, nuggets)
            if len(result) != len(nuggets) or any(n.assignment == "failed" for n in result):
                raise EvaluationFailure("Incomplete nugget assignments")
            return result
        except Exception as exc:
            nugget_errors.append(type(exc).__name__)
            raise
        finally:
            self.assigner_llm.run = base_run
            self.assigner_llm.model = original_model

    nug_mod.Nuggetizer.assign = bounded_assign

    os.environ["OPENAI_API_BASE"] = args.backend
    os.environ["OPENAI_BASE_URL"] = args.backend
    os.environ["OPENAI_API_KEY"] = "local"
    lotus.settings.configure(
        lm=LM(
            model=f"openai/{args.model_name}",
            api_base=args.backend,
            api_key="local",
            max_tokens=1024,
            max_ctx_len=16384,
            max_batch_size=16,
            temperature=0.0,
        ),
        enable_cache=False,
    )

    dataset = pd.read_csv(args.dataset_dir / "papers_with_related_works.csv")
    fixed_nuggets = ensure_fixed_nuggets(args.dataset_dir, args.output_root / "fixed_nuggets")
    important_path = str(args.dataset_dir / "important_citations.csv")
    selected_rows = getattr(args, "rows", None)
    if selected_rows is not None and (len(set(selected_rows)) != len(selected_rows)
                                       or any(i < 0 or i >= len(dataset) for i in selected_rows)):
        raise ValueError("Scoring rows must be unique valid dataset indices")
    file_ids = [str(i) for i in (selected_rows if selected_rows is not None else range(args.count))]
    metrics = getattr(args, "metrics", None) or EVAL_METRICS

    arms = tuple(args.arms) if getattr(args, "arms", None) else ARMS
    summary = {
        "model": args.model_name,
        "count": len(file_ids),
        "metrics": list(metrics),
        "arms": {arm: {} for arm in arms},
        "status": "running",
        "protocol": {
            "structured_judge_max_attempts": 3,
            "initial_temperature": 0.0,
            "retry_temperature": 0.2,
            "retry_scope": "invalid items only, per trial",
            "structured_output_instruction": "compact JSON, no blank lines or prose",
            "slurm_structured_output_config": {"backend": "xgrammar", "disable_any_whitespace": True},
            "trial_execution": "sequential; two trials retained for citation relevance",
            "judge_max_tokens": 1024,
            "missing_or_failed_scores": None,
            "aggregation": "all-question mean is null unless every question succeeded; mean_valid is partial",
            "coverage_relevance_trial": 1,
            "coverage_relevance_scale": 0.5,
        },
    }
    save_checkpoint(args.score_output / "summary.json", summary)

    for arm in arms:
        # Suite judges run concurrently: keep their generated exports private.
        export_root = args.score_output if os.getenv("DS_SUITE_RELEASE") else args.output_root
        input_folder = export_root / "deepscholar_input" / arm
        input_folder.mkdir(parents=True, exist_ok=True)
        for fid in file_ids:
            folder_path = input_folder / fid
            if not (folder_path / "intro.md").exists():
                run_dir = args.output_root / "runs" / arm / f"q{int(fid):02d}"
                if (run_dir / "outcome.json").exists():
                    outcome = json.loads((run_dir / "outcome.json").read_text())
                    if outcome.get("status") == "completed":
                        tmp_exp = export_root / "exports_tmp" / arm / fid
                        if not tmp_exp.exists():
                            export(run_dir, tmp_exp)
                        if folder_path.exists():
                            raise FileExistsError("Preserve partial scorer export: " + str(folder_path))
                        shutil.copytree(tmp_exp / "deepscholar" / "input" / fid, folder_path)
        parsers, unavailable = {}, {}
        for fid in file_ids:
            folder_path = input_folder / fid
            if not (folder_path / "intro.md").exists():
                unavailable[fid] = "missing_report"
                continue
            try:
                parser = get_parser(
                    {"mode": ParserType.DEEPSCHOLAR_BASE, "file_id": fid, "dataset": dataset},
                    str(folder_path),
                )
                if parser.docs:
                    parsers[fid] = parser
                else:
                    unavailable[fid] = "empty_parsed_documents"
            except Exception as exc:
                unavailable[fid] = type(exc).__name__

        arm_scores = {"n_parsed": len(parsers), "per_metric": {}, "per_question": {},
                      "metric_counts": {}, "per_metric_valid_mean": {}}
        summary["arms"][arm] = arm_scores
        for metric_name in metrics:
            ef = EvaluationFunction(metric_name)
            scale = 0.5 if metric_name == "coverage_relevance_rate" else 1.0
            cells = []
            for fid in file_ids:
                context.update(arm=arm, metric=metric_name, question_id=fid)
                if fid in unavailable:
                    cell = {"status": "failed", "value": None, "error_type": unavailable[fid]}
                else:
                    def calculate():
                        nugget_errors.clear()
                        failures = Path(os.environ["MOT_OA_SCORER_FAILURES"]) if os.environ.get("MOT_OA_SCORER_FAILURES") else None
                        before = failures.stat().st_size if failures and failures.exists() else 0
                        value = ef.calculate(
                            {"deepscholar_base": [parsers[fid]]},
                            output_dir=str(args.score_output / arm / metric_name / fid),
                            important_citations_path=important_path,
                            nugget_groundtruth_dir_path=str(fixed_nuggets),
                        )
                        if metric_name == "document_importance" and failures and failures.exists() and failures.stat().st_size > before:
                            raise EvaluationFailure("Citation-count provider lookup failed")
                        if metric_name == "nugget_coverage" and nugget_errors:
                            raise EvaluationFailure("Nugget assignment failed")
                        return value
                    cell = evaluate_cell(
                        calculate, metric_name, scale)
                cells.append(cell)
                arm_scores["per_question"].setdefault(fid, {})[metric_name] = cell
                totals = metric_totals(cells, len(file_ids))
                arm_scores["metric_counts"][metric_name] = totals
                arm_scores["per_metric"][metric_name] = totals["mean_all_questions"]
                arm_scores["per_metric_valid_mean"][metric_name] = totals["mean_valid"]
                save_checkpoint(args.score_output / "summary.json", summary)

    summary["status"] = "completed_with_failures" if any(
        cell["status"] == "failed"
        for arm in summary["arms"].values()
        for metrics in arm["per_question"].values()
        for cell in metrics.values()
    ) else "completed"
    save_checkpoint(args.score_output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate")
    gen.add_argument("--dataset-dir", type=Path, required=True)
    gen.add_argument("--output-root", type=Path, required=True)
    gen.add_argument("--tokenizer", type=Path, required=True)
    gen.add_argument("--backend", required=True)
    gen.add_argument("--model-name", default="Qwen/Qwen3-8B")
    gen.add_argument("--count", type=int, default=10)
    gen.add_argument("--retry-failed-from", type=Path)

    sc = sub.add_parser("score")
    sc.add_argument("--eval-repo", type=Path, required=True)
    sc.add_argument("--dataset-dir", type=Path, required=True)
    sc.add_argument("--output-root", type=Path, required=True)
    sc.add_argument("--score-output", type=Path, required=True)
    sc.add_argument("--backend", required=True)
    sc.add_argument("--model-name", required=True)
    sc.add_argument("--count", type=int, default=10)
    sc.add_argument("--rows", type=int, nargs="+", help="Score only these zero-based dataset rows")
    sc.add_argument("--metrics", nargs="+", choices=EVAL_METRICS, help="Score only these metrics")
    sc.add_argument("--arms", nargs="+", default=None)

    args = parser.parse_args()
    if args.command == "generate":
        run_generate(args)
    else:
        run_score(args)


if __name__ == "__main__":
    main()
