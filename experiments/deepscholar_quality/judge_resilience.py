"""Local judge validation and checkpoint helpers; no benchmark-content logging."""
from contextlib import contextmanager
import importlib
import json
import math

from pydantic import ValidationError


class EvaluationFailure(RuntimeError):
    pass


def save_checkpoint(path, summary):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def validated_trials(docs, response_format, n_trials, call, record):
    """Keep valid batch responses and retry only malformed items, three calls max."""
    trials = []
    for trial in range(n_trials):
        values = [None] * len(docs)
        pending = list(range(len(docs)))
        for attempt in range(3):
            if not pending:
                break
            result = call([docs[i] for i in pending], attempt)
            raw = result.raw_outputs
            if len(raw) != len(pending):
                raise EvaluationFailure("Judge response count mismatch")
            invalid = []
            for index, output in zip(pending, raw):
                try:
                    values[index] = response_format.model_validate_json(output)
                except ValidationError as exc:
                    invalid.append(index)
                    record({
                        "trial": trial, "item_index": index, "attempt": attempt + 1,
                        "status": "invalid",
                        "error_types": sorted({e["type"] for e in exc.errors(
                            include_input=False, include_context=False, include_url=False)}),
                    })
                else:
                    record({"trial": trial, "item_index": index,
                            "attempt": attempt + 1, "status": "valid"})
            pending = invalid
        if pending:
            raise EvaluationFailure("Structured judge retries exhausted")
        trials.append(values)
    return trials


@contextmanager
def json_judge_retries(record):
    """Scope the compatibility patch to this runner; keep upstream files intact."""
    import lotus
    module = importlib.import_module("lotus.evals.llm_as_judge")
    original = module.llm_as_judge

    def judge(docs, model, judge_instruction, response_format=None, n_trials=1, **kwargs):
        if response_format is None:
            return original(docs, model, judge_instruction, n_trials=n_trials, **kwargs)
        if kwargs.get("strategy") in (module.ReasoningStrategy.COT, module.ReasoningStrategy.ZS_COT):
            raise ValueError("Structured judge responses require a non-COT strategy")
        enabled = lotus.settings.enable_cache
        lotus.settings.enable_cache = False
        try:
            def call(batch, attempt):
                options = dict(kwargs)
                prompt = options.pop("system_prompt", None) or (
                    "You are an intelligent, rigorous, and fair evaluator.")
                prompt += (
                    " Return exactly one compact JSON object matching the response schema."
                    " Do not emit blank lines, Markdown, or text outside that object."
                )
                if attempt:
                    options["temperature"] = 0.2
                    prompt += " Your previous response was invalid JSON. Close every string and object."
                return module.sem_map(
                    batch, model, judge_instruction, system_prompt=prompt,
                    response_format=response_format, **options)
            return validated_trials(docs, response_format, n_trials, call, record)
        finally:
            lotus.settings.enable_cache = enabled

    module.llm_as_judge = judge
    try:
        yield
    finally:
        module.llm_as_judge = original


def evaluate_cell(calculate, metric, scale=1.0):
    """One question/metric is a failure boundary; never manufacture a zero."""
    try:
        frame = calculate()["deepscholar_base"]
        if len(frame) != 1 or metric not in frame.columns:
            raise EvaluationFailure("Missing or ambiguous metric result")
        value = float(frame.iloc[0][metric]) * scale
        if not math.isfinite(value):
            raise EvaluationFailure("Non-finite metric result")
        return {"status": "completed", "value": value}
    except Exception as exc:
        # Exception strings can contain prompts and generated answers.
        return {"status": "failed", "value": None, "error_type": type(exc).__name__}


def metric_totals(cells, expected_count):
    values = [c["value"] for c in cells if c["status"] == "completed"]
    complete = len(values) == expected_count
    valid_mean = sum(values) / len(values) if values else None
    return {
        "completed_count": len(values),
        "failed_count": sum(c["status"] == "failed" for c in cells),
        "pending_count": expected_count - len(cells),
        "mean_valid": valid_mean,
        "mean_all_questions": valid_mean if complete else None,
    }
