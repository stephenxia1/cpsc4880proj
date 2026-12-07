"""Batch-score completed ResearchQA runs with a local OpenAI-compatible judge."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit

import openai

from experiments.deepscholar_quality.phi4 import LABELS, parse_ratings
from scripts.baseline_release import load_release, verify_artifact


def load_scorer(vendor_dir: Path):
    spec = importlib.util.spec_from_file_location("batch_rqa_coverage", vendor_dir / "compute_coverage.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    mod.logger.disabled = True
    return mod


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--rubric-file", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--score-output", type=Path, required=True)
    parser.add_argument("--arm", default="deepscholar")
    parser.add_argument("--backend", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    release, _ = load_release()
    verify_artifact(release, args.manifest)
    verify_artifact(release, args.rubric_file)
    endpoint = urlsplit(args.backend)
    if endpoint.scheme != "http" or endpoint.hostname != "127.0.0.1" or endpoint.path != "/v1":
        raise ValueError("Local judge endpoint required")

    vendor_dir = Path(os.environ.get(
        "DS_RESEARCHQA_EVAL_DIR",
        Path(__file__).resolve().parents[1] / "third_party/dr-tulu/agent/evaluation/research_qa_eval",
    ))
    scorer = load_scorer(vendor_dir)
    rubrics = {item.id: item for item in scorer.load_researchqa_data(str(args.rubric_file))}

    items = json.loads(args.manifest.read_text(encoding="utf-8"))
    runs_dir = args.output_root / "runs" / args.arm
    args.score_output.mkdir(parents=True, exist_ok=False)
    summary_path = args.score_output / "summary.json"
    per_case_path = args.score_output / "per_question.jsonl"

    done = {}
    if per_case_path.exists():
        for line in per_case_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["case_id"]] = row

    client = openai.OpenAI(base_url=args.backend, api_key="local", max_retries=0, timeout=180)
    if args.model_name not in {m.id for m in client.models.list().data}:
        raise ValueError("Unexpected served judge")

    def call_judge(prompt: str, count: int) -> list[str]:
        last_err = None
        extra = {"chat_template_kwargs": {"enable_thinking": False}} if "Qwen" in args.model_name else None
        for attempt in range(3):
            kwargs = dict(
                model=args.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0 if attempt == 0 else 0.2,
                max_tokens=512,
            )
            if extra is not None:
                kwargs["extra_body"] = extra
            resp = client.chat.completions.create(**kwargs)
            text = resp.choices[0].message.content or ""
            try:
                return parse_ratings(text, count)
            except ValueError as exc:
                last_err = exc
        raise ValueError(f"Judge format failed after 3 attempts: {last_err}")

    def score_one(item: dict) -> dict:
        case_id = item["case_id"]
        orig_id = item["request"]["original_id"]
        if case_id in done:
            return done[case_id]
        run_dir = runs_dir / case_id
        outcome_path = run_dir / "outcome.json"
        if not outcome_path.exists():
            return {"case_id": case_id, "original_id": orig_id, "status": "missing_run", "coverage_percent": None}
        outcome = json.loads(outcome_path.read_text(encoding="utf-8"))
        if outcome.get("status") != "completed":
            return {"case_id": case_id, "original_id": orig_id, "status": "generation_failed",
                    "error": outcome.get("error"), "coverage_percent": None}
        try:
            answer = (run_dir / "intro.md").read_text(encoding="utf-8")
            r_item = rubrics[orig_id]
            if r_item.query != item["request"]["prompt"]:
                raise ValueError("Question/rubric mismatch")
            rubric_texts = [r.rubric_item for r in r_item.rubric]
            if not rubric_texts:
                raise ValueError("Empty rubric")
            scores = []
            for i in range(0, len(rubric_texts), 10):
                batch = rubric_texts[i:i + 10]
                prompt = scorer.build_prompt(answer, batch)
                try:
                    scores.extend(call_judge(prompt, len(batch)))
                except ValueError:
                    for single in batch:
                        sprompt = scorer.build_prompt(answer, [single])
                        scores.extend(call_judge(sprompt, 1))
            cov = 100.0 * scorer.compute_coverage_score([{"score": s} for s in scores])
            return {
                "case_id": case_id, "original_id": orig_id, "status": "completed",
                "answer_sha256": hashlib.sha256(answer.encode()).hexdigest(),
                "coverage_percent": cov, "rubric_items": len(scores),
                "label_counts": {lbl: scores.count(lbl) for lbl in LABELS},
            }
        except Exception as exc:
            return {"case_id": case_id, "original_id": orig_id, "status": "judge_failed",
                    "error": f"{type(exc).__name__}: {exc}", "coverage_percent": None}

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(score_one, items):
            results.append(res)
            if res["case_id"] not in done:
                with per_case_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(res) + "\n")

    scored = [r["coverage_percent"] for r in results if r["status"] == "completed"]
    gen_failed = sum(1 for r in results if r["status"] == "generation_failed")
    judge_failed = sum(1 for r in results if r["status"] == "judge_failed")
    missing = sum(1 for r in results if r["status"] == "missing_run")
    summary = {
        "status": "completed" if judge_failed == 0 and missing == 0 and gen_failed == 0 else "completed_with_failures",
        "model": args.model_name,
        "arm": args.arm,
        "total_questions": len(items),
        "n_scored": len(scored),
        "n_generation_failed": gen_failed,
        "n_judge_failed": judge_failed,
        "n_missing": missing,
        "mean_coverage_scored": sum(scored) / len(scored) if scored else None,
        "mean_coverage_all_zero_for_failed": sum(scored) / len(items) if items else None,
        "comparable_to_published_gpt_judge_scores": False,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
