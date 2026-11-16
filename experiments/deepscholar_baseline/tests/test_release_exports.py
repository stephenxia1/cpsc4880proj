import asyncio
import json
from pathlib import Path

import pandas as pd
import pytest

from experiments.deepscholar_baseline.budget import GuardError
from experiments.deepscholar_baseline.exports import export
from experiments.deepscholar_baseline.integration import Request, run_one
from experiments.deepscholar_baseline.launch import freeze, check, sha

ROOT = Path(__file__).resolve().parents[3]


def test_release_verifies_inputs_and_rejects_mutation(tmp_path):
    request = tmp_path / "request.json"
    request.write_text(json.dumps(dict(example_id="fixture", benchmark="researchqa",
                                      prompt="OPAQUE_OFFLINE", original_id="fixture")))
    scope = tmp_path / "scope.json"
    scope.write_text(json.dumps(dict(
        scope="approved_nonbiological_development", request_sha256=sha(request),
        existing_dataset_provenance="OFFLINE_FIXTURE_ONLY", approval_reference="OFFLINE_FIXTURE_ONLY",
    )))
    bundle = tmp_path / "bundle"
    freeze(request, scope, ROOT / "configs/deepscholar_baseline/qwen3_8b_agentic.yaml",
           ROOT / "configs/deepscholar_baseline/readiness_limits.yaml", bundle)
    assert check(bundle)["inference_launched"] is False
    (bundle / "request.json").write_text("{}")
    with pytest.raises(GuardError):
        check(bundle)


def test_release_rejects_missing_scope(tmp_path):
    request, scope = tmp_path / "request.json", tmp_path / "scope.json"
    request.write_text(json.dumps(dict(example_id="fixture", benchmark="researchqa",
                                      prompt="OPAQUE_OFFLINE", original_id="fixture")))
    scope.write_text("{}")
    with pytest.raises(GuardError):
        freeze(request, scope, ROOT / "configs/deepscholar_baseline/qwen3_8b_agentic.yaml",
               ROOT / "configs/deepscholar_baseline/readiness_limits.yaml", tmp_path / "bundle")
    assert not (tmp_path / "bundle").exists()


def test_drb_native_narrative_export(tmp_path):
    async def pipeline(**kwargs):
        return "Narrative\n## Research papers\nTABLE", pd.DataFrame([
            dict(url="https://example.invalid/source", title="Fixture", snippet="Opaque")
        ]), {"intro_section": "Narrative [source](https://example.invalid/source)"}
    run = tmp_path / "run"
    asyncio.run(run_one(Request("fixture", "drb2", "OPAQUE_OFFLINE", task_index=3), None, pipeline, run))
    dest = export(run, tmp_path / "export")
    body = (dest / "drb2/report/deepscholar_base/idx-3.md").read_text()
    assert body == "Narrative [source](https://example.invalid/source)"
    assert "TABLE" not in body


def test_failed_generation_cannot_be_exported(tmp_path):
    async def pipeline(**kwargs):
        return "", None, {"error": "offline failure"}
    run = tmp_path / "failed"
    asyncio.run(run_one(Request("fixture", "researchqa", "OPAQUE_OFFLINE"), None, pipeline, run))
    with pytest.raises(GuardError):
        export(run, tmp_path / "export")
    assert not (tmp_path / "export").exists()
