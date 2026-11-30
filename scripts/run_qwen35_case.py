"""Execute a frozen larger-model case through the existing guarded runtime."""
import argparse
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path

import yaml

from experiments.deepscholar_baseline.budget import GuardError
from experiments.deepscholar_baseline.integration import Request, Settings, _write_json
from experiments.deepscholar_baseline.launch import check, load_limits, sha
from experiments.deepscholar_baseline.provider_preflight import validate

MODEL = "Qwen/Qwen3.5-122B-A10B"
REVISION = "dc4d348443bc740c68e2d77492492c11606384d5"


def verify_release(root, manifest):
    for name, digest in manifest["orchestration_sha256"].items():
        if sha(root / name) != digest:
            raise GuardError("Released orchestration changed: " + name)
    model = manifest["model_snapshot"]
    snapshot = Path(model["snapshot"])
    if model["model"] != MODEL or model["revision"] != REVISION or snapshot.name != REVISION:
        raise GuardError("Unexpected larger-model snapshot")
    if not {"tokenizer.json", "config.json", "tokenizer_config.json"} <= model["metadata_sha256"].keys():
        raise GuardError("Missing pinned model metadata")
    for name, digest in model["metadata_sha256"].items():
        if Path(name).name != name or sha(snapshot / name) != digest:
            raise GuardError("Pinned model metadata changed: " + name)
    kernel = manifest["kernel_preflight"]
    if kernel["status"] != "compiled" or sha(Path(kernel["library"])) != kernel["library_sha256"]:
        raise GuardError("Verified kernel cache changed")
    return snapshot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--provider-preflight", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or os.environ.get("DS_AUTHORIZE_LIVE") != "yes":
        raise GuardError("Explicit authorization and a Slurm allocation are required")
    root = Path(os.environ["DS_ROOT"])
    manifest = json.loads(Path(os.environ["DS_RUN_MANIFEST"]).read_text())
    snapshot = verify_release(root, manifest)
    if args.bundle.resolve() not in {
        (root / f"releases/{manifest['prefix']}-{case['case']}-{arm}").resolve()
        for case in manifest["questions"] for arm in manifest["arms"]
    }:
        raise GuardError("Bundle outside the released comparison")
    check(args.bundle)
    settings = Settings(**yaml.safe_load((args.bundle / "config.yaml").read_text()))
    if settings.model != "openai/" + MODEL:
        raise GuardError("Bundle and served model differ")
    settings = replace(settings, api_base=args.backend)
    limits = load_limits(args.bundle / "limits.yaml")
    preflight = validate(json.loads(args.provider_preflight.read_text()),
                         limits, sha(args.bundle / "freeze.json"))
    from tokenizers import Tokenizer
    from experiments.deepscholar_baseline.runtime import run_guarded
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    request = Request.from_dict(json.loads((args.bundle / "request.json").read_text()))
    outcome = asyncio.run(run_guarded(
        request, settings, limits, root / "third_party/deepscholar-bench",
        root / ".cache/deepscholar-overlays", args.output, tokenizer=tokenizer,
        model_key="local", provider_preflight=preflight,
    ))
    _write_json(args.output / "tokenizer-provenance.json", {
        "model": MODEL, "revision": REVISION, "local_file": str(snapshot / "tokenizer.json"),
        "sha256": sha(snapshot / "tokenizer.json"),
    })
    print(json.dumps(outcome, indent=2), flush=True)
    return 0 if outcome["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
