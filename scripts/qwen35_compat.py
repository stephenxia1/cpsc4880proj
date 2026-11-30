"""Live-model, fixture-evidence smoke test. Not a research-quality experiment."""
import asyncio
from dataclasses import replace
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import xml.sax.saxutils

import httpx
from tokenizers import Tokenizer
import yaml

from experiments.deepscholar_baseline.budget import MatchedLimits
from experiments.deepscholar_baseline.integration import Request, Settings
from experiments.deepscholar_baseline.planner_tools import plan_schema
from experiments.deepscholar_baseline.runtime import run_guarded

ROOT = Path(os.environ["DS_ROOT"])
OUTPUT = Path(os.environ.get("DS_COMPAT_OUTPUT", str(ROOT / "results/qwen35-compat-v1")))
MODEL = "Qwen/Qwen3.5-122B-A10B"
TOPIC = "Explain how the fictional Lumen queue batches messages and acknowledges delivery."
ABSTRACT = (
    "This synthetic fixture describes the fictional Lumen queue, not a real research finding. "
    "The Lumen queue groups pending messages into batches of up to eight messages. A batch is "
    "flushed when full or after a ten millisecond timer expires. The receiver acknowledges "
    "each message using its unique identifier. Unacknowledged messages are retried after a "
    "timeout. Identifiers let the receiver detect duplicate deliveries. Larger batches reduce "
    "per-message overhead but increase waiting time at low load. These are illustrative rules "
    "for testing a software pipeline, not empirical results."
)


def transport(request):
    if request.url.host == "api.openalex.org":
        if "/https://doi.org/" in request.url.path:
            return httpx.Response(200, json={"id": "https://openalex.org/W1", "referenced_works": []})
        return httpx.Response(200, json={"results": []})
    if "/html/" in request.url.path:
        return httpx.Response(200, text="<section><h2>Lumen queue</h2><p>" +
                              ABSTRACT + "</p></section>",
                              headers={"content-type": "text/html"})
    body = ('<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"><entry>'
            '<id>http://arxiv.org/abs/2001.00001v1</id>'
            '<title>Fictional Lumen Queue: Batching and Acknowledgment</title>'
            '<summary>' + xml.sax.saxutils.escape(ABSTRACT) + '</summary>'
            '<published>2020-01-01T00:00:00Z</published>'
            '<updated>2020-01-01T00:00:00Z</updated></entry></feed>')
    return httpx.Response(200, content=body.encode(), headers={"content-type": "application/atom+xml"})


def main():
    preparation = json.loads((OUTPUT / "preparation.json").read_text())
    snapshot = Path(preparation["snapshot"])
    for name, digest in preparation["metadata_sha256"].items():
        if hashlib.sha256((snapshot / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError("Model metadata changed: " + name)
    backend = os.environ["DS_COMPAT_BACKEND"]
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    summary = {"status": "running", "model": MODEL, "revision": preparation["revision"],
               "scope": "live model, synthetic fixture evidence; not quality evaluation",
               "structured_tools": {}, "pipelines": {}}

    def save():
        (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    save()
    try:
        # Check each seed-action schema separately, without mistaking forced use
        # for evidence that the adaptive planner prefers these tools.
        schema = plan_schema({"S1": {}}, "planner_fixed")
        with httpx.Client(timeout=300) as client:
            response = client.post(backend + "/chat/completions", json={
                "model": MODEL, "messages": [
                    {"role": "system", "content": "Return a valid plan using the required schema."},
                    {"role": "user", "content": "The available source is S1. Plan the two required actions."}],
                "temperature": 0, "max_tokens": 512,
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": schema.__name__, "strict": True, "schema": schema.model_json_schema()}},
            })
            response.raise_for_status()
            plan = schema.model_validate_json(response.json()["choices"][0]["message"]["content"])
            summary["structured_tools"] = plan.model_dump()
        for arm in ("deepscholar", "planner_tools", "planner_fixed"):
            settings = Settings(**yaml.safe_load(
                (ROOT / f"configs/deepscholar_baseline/matched_{arm}.yaml").read_text()))
            settings = replace(settings, model="openai/" + MODEL, api_base=backend)
            result = asyncio.run(run_guarded(
                Request("lumen-compat", "researchqa", TOPIC, original_id="synthetic-compat-only"),
                settings, MatchedLimits(), ROOT / "third_party/deepscholar-bench",
                ROOT / ".cache/deepscholar-overlays", OUTPUT / arm,
                tokenizer=tokenizer, model_key="local",
                retrieval_client=httpx.Client(transport=httpx.MockTransport(transport)),
            ))
            summary["pipelines"][arm] = result
            save()
            if result["status"] != "completed":
                raise RuntimeError("Compatibility pipeline failed: " + arm)
        summary["status"] = "completed"
        summary["next_gate"] = "Ready to freeze a matched larger-model comparison; no quality conclusion."
    except Exception as exc:
        summary.update(status="failed", error=str(exc))
        raise
    finally:
        save()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
