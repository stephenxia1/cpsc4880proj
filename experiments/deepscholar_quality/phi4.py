"""Fixed open-weight judge for a few saved answers, not benchmark expansion.

The arms judged are quality-status.json's `arm_order` when present (see build_root.py),
otherwise the original four comparison arms; the question is its `original_id`, otherwise
the battery-engineering development question of the v1-v3 runs.
"""
import argparse
import hashlib
import importlib.util
import json
import logging
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

from mot.benchmarks.researchqa import rating_lines

MODEL = "microsoft/phi-4"
REVISION = "2db69c1c3e91a05d2c64a3185acfbaf36f744e25"
QWEN_MODEL = "Qwen/Qwen3-8B"
QWEN_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
REVISIONS = {
    MODEL: REVISION,
    QWEN_MODEL: QWEN_REVISION,
    "AtlaAI/Selene-1-Mini-Llama-3.1-8B": "427792f1c3e2073cb7da216924fd884b1ba496e0",
    "mistralai/Mistral-Small-24B-Instruct-2501": "9527884be6e5616bdd54de542f9ae13384489724",
}
ARMS = ("deepscholar", "simple", "mot", "mot_no_specialization")
ORIGINAL_ID = "174539435612738909-s4"
LABELS = ("Not at all", "Barely", "Moderately", "Mostly", "Completely")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def parse_ratings(text, count):
    """Official compute_coverage line split after mot.benchmarks.researchqa.rating_lines."""
    reduced = rating_lines(text.split("</think>")[-1])
    scores = [s.strip() for s in reduced.split("\n") if s.strip()]
    if len(scores) != count or any(s not in LABELS for s in scores):
        raise ValueError(f"Expected {count} valid ratings, got {len(scores)}")
    return scores


def inputs(root):
    status = json.loads((root / "quality-status.json").read_text())
    vendor = root / "vendor/dr-tulu/agent/evaluation/research_qa_eval"
    for name, digest in status["scorer_sha256"].items():
        if sha(vendor / name) != digest:
            raise ValueError("Official scorer differs from pinned source")
    spec = importlib.util.spec_from_file_location("scoped_researchqa_coverage", vendor / "compute_coverage.py")
    scorer = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = scorer
    spec.loader.exec_module(scorer)
    # Upstream malformed-output warnings can echo raw rubric text.
    scorer.logger.disabled = True
    original_id = status.get("original_id", ORIGINAL_ID)
    rows = scorer.load_researchqa_data(str(vendor / "data/valid.json"))
    if len(rows) != 1 or rows[0].id != original_id:
        raise ValueError("Expected exactly the approved development rubric")
    answers = {}
    for arm in status.get("arm_order", ARMS):
        rows_out = [json.loads(line) for line in (root / arm / "outputs.jsonl").read_text().splitlines()]
        if len(rows_out) != 1 or rows_out[0]["original_data"]["orig_id"] != original_id:
            raise ValueError("Unexpected scoring scope")
        answer = rows_out[0]["final_response"]
        if hashlib.sha256(answer.encode()).hexdigest() != status["arms"][arm]["answer_sha256"]:
            raise ValueError("Saved answer changed")
        answers[arm] = answer
    return scorer, rows[0], answers, vendor


def protocol(root):
    scorer, item, answers, vendor = inputs(root)
    return {
        "model": MODEL, "revision": REVISION, "dtype": "bfloat16",
        "context_tokens": 16384, "max_output_tokens": 512,
        "temperature": 0, "seed": 0, "max_format_attempts": 3,
        "rubric_batch_size": 10, "rubric_items": len(item.rubric),
        "rubric_sha256": sha(vendor / "data/valid.json"),
        "original_id": item.id,
        "scorer_sha256": sha(vendor / "compute_coverage.py"),
        "parser_sha256": sha(Path(__file__)),
        "arms": list(answers),
        "answer_sha256": {arm: hashlib.sha256(answer.encode()).hexdigest()
                          for arm, answer in answers.items()},
        "scope": "one approved ResearchQA validation case; development only",
        "metric": "rubric coverage, not factual/citation-support accuracy",
        "comparable_to_published_gpt_judge_scores": False,
    }


def prepare(root, cache, *, model_name=MODEL):
    from huggingface_hub import snapshot_download
    revision = REVISIONS[model_name]
    slug = model_name.replace("/", "__")
    expected = {**protocol(root), "model": model_name, "revision": revision}
    target = root / f"{slug}.protocol.json"
    write(target, expected)
    snapshot = Path(snapshot_download(
        model_name, revision=revision, cache_dir=cache,
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.tiktoken", "*.txt"],
        ignore_patterns=["consolidated.safetensors"],
        max_workers=4,
    ))
    if snapshot.name != revision or not list(snapshot.glob("*.safetensors")):
        raise ValueError("Missing pinned judge weights")
    manifest = {"snapshot": str(snapshot), "revision": revision,
                "protocol_sha256": sha(target),
                "metadata_sha256": {p.name: sha(p) for p in snapshot.glob("*.json")},
                "weights": {p.name: p.stat().st_size for p in snapshot.glob("*.safetensors")}}
    write(root / f"{slug}.model.json", manifest)
    print(json.dumps({"prepared": True, "model": model_name, "revision": revision,
                      "snapshot": str(snapshot), "inference_calls": 0}))


def judge(root, base, output, *, model_name=MODEL):
    import openai
    scorer, item, answers, vendor = inputs(root)
    parsed = urlsplit(base)
    if parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or parsed.path != "/v1":
        raise ValueError("Judge must use an explicit loopback endpoint")
    client = openai.OpenAI(base_url=base, api_key="local", max_retries=0, timeout=120)
    metadata = client.models.list()
    if model_name not in {m.id for m in metadata.data}:
        raise ValueError("Unexpected served judge model")
    output.mkdir(parents=True, exist_ok=False)
    expected = {
        **protocol(root),
        "model": model_name,
        "revision": REVISIONS.get(model_name, REVISION),
    }
    state = {"status": "running", "protocol": expected, "arms": {},
             "model_calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    write(output / "summary.json", state)
    current_purpose = "init"
    call_attempts = {}

    def local_call_gpt(prompt: str, model: str = model_name) -> str:
        attempt = call_attempts.get(prompt, 0) + 1
        call_attempts[prompt] = attempt
        extra = {"chat_template_kwargs": {"enable_thinking": False}} if "Qwen" in model_name else None
        temp = 0.0 if attempt == 1 else 0.2
        response = client.chat.completions.create(
            model=model_name, messages=[{"role": "user", "content": prompt}],
            temperature=temp, seed=attempt - 1, max_tokens=512, extra_body=extra)
        usage = response.usage
        if usage is None:
            raise ValueError("Judge returned no usage")
        state["model_calls"] += 1
        state["prompt_tokens"] += usage.prompt_tokens
        state["completion_tokens"] += usage.completion_tokens
        text = response.choices[0].message.content or ""
        reduced = rating_lines(text.split("</think>")[-1])
        with (output / "judge-trace.RESTRICTED.jsonl").open("a") as f:
            f.write(json.dumps({"purpose": current_purpose, "model": model_name,
                                "attempt": attempt, "temperature": temp,
                                "prompt": prompt, "response": text, "reduced": reduced,
                                "finish_reason": response.choices[0].finish_reason,
                                "usage": usage.model_dump()}) + "\n")
        write(output / "summary.json", state)
        return reduced

    upstream_call = scorer.call_gpt
    scorer.call_gpt = local_call_gpt
    try:
        # Official compute_coverage loop body with swapped call_gpt.
        rubrics = [r.rubric_item for r in item.rubric]
        for arm in answers:
            current_purpose = arm
            scores = []
            for i in range(0, len(rubrics), 10):
                batch = rubrics[i:i + 10]
                prompt = scorer.build_prompt(answers[arm], batch)
                try:
                    scores.extend(scorer.process_batch_with_retry(prompt, batch, model_name, item.id))
                except scorer.BatchProcessingError:
                    # If an 8B judge miscounts unnumbered lines across all batch
                    # retries, score each rubric item individually with the same prompt.
                    for single in batch:
                        sprompt = scorer.build_prompt(answers[arm], [single])
                        scores.extend(scorer.process_batch_with_retry(sprompt, [single], model_name, item.id))
            coverage = scorer.compute_coverage_score([{"score": s} for s in scores])
            state["arms"][arm] = {"coverage_percent": 100 * coverage,
                                  "rubric_items": len(scores),
                                  "label_counts": {label: scores.count(label) for label in LABELS}}
            with (output / "ratings.RESTRICTED.jsonl").open("a") as f:
                f.write(json.dumps({"arm": arm, "labels": scores}) + "\n")
            write(output / "summary.json", state)
        state["status"] = "completed"
    except Exception as exc:
        state["status"] = "failed"
        state["error_type"] = type(exc).__name__
        raise
    finally:
        scorer.call_gpt = upstream_call
        write(output / "summary.json", state)
        client.close()
    print(json.dumps(state))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "judge"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--base")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model-name", default=MODEL)
    args = parser.parse_args()
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.mode == "prepare":
        if args.cache is None:
            parser.error("--cache required")
        prepare(args.root, args.cache, model_name=args.model_name)
    else:
        if not args.base or args.output is None:
            parser.error("--base and --output required")
        judge(args.root, args.base, args.output, model_name=args.model_name)


if __name__ == "__main__":
    main()
