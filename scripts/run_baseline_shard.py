"""Run a resumable shard of benchmark tasks against a local vLLM server."""
import argparse
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path

from tokenizers import Tokenizer
import yaml

from experiments.deepscholar_baseline.budget import MatchedLimits
from experiments.deepscholar_baseline.integration import Request, Settings
from experiments.deepscholar_baseline.launch import ROOT
from experiments.deepscholar_baseline.runtime import load_runtime, run_guarded
from scripts.baseline_release import load_release, released_arm, verify_artifact
from scripts.baseline_outcomes import expected_failure, provider_interruption


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--max-tokens", type=int, default=1_000_000)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or os.environ.get("DS_AUTHORIZE_LIVE") != "yes":
        raise RuntimeError("Slurm allocation and explicit live authorization required")
    release, snapshot = load_release()
    verify_artifact(release, args.manifest)
    phases = [p for p in release["phases"] if p["manifest"] == str(args.manifest)]
    if len(phases) != 1 or args.output_root != Path(release["output_root"]) / phases[0]["name"]:
        raise RuntimeError("Manifest/output pair outside the released suite")
    if os.environ.get("DS_SEARCH_BACKEND", "arxiv") != phases[0].get("search_backend", "arxiv"):
        raise RuntimeError("Search backend outside the released suite")
    arm = released_arm(release)
    pilot = os.environ.get("DS_PILOT_POLICY")
    if pilot is not None and (arm != "planner_augmented_hop"
                              or pilot not in phases[0].get("pilot_policies", ())):
        raise RuntimeError("Pilot policy was not released")
    if bool(pilot) != bool(phases[0].get("pilot_policies")):
        raise RuntimeError("Pilot phase cannot use the report runner")
    forced = arm in {"planner_search_hop", "planner_search_read"} or bool(pilot)
    config_arm = "planner_tools" if forced or arm == "planner_augmented_hop" else arm
    if arm in {"postfilter_hop", "facet_mot", "facet_mot_outline", "facet_mot_v2", "facet_mot_v3", "facet_mot_v4", "facet_mot_v4_no_outline", "facet_mot_v5", "simple"}:
        config_arm = "deepscholar"
    if args.config.resolve() != (ROOT / f"configs/deepscholar_baseline/qwen35_{config_arm}.yaml").resolve():
        raise RuntimeError("Configuration outside the released baseline")
    if args.tokenizer.resolve() != (snapshot / "tokenizer.json").resolve():
        raise RuntimeError("Tokenizer is not from the released model snapshot")
    items = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not 0 <= args.start < args.end <= len(items):
        raise ValueError("Invalid released shard range")
    shard = items[args.start:args.end]
    retry_rows = phases[0].get("retry_rows")
    if retry_rows is not None and (sorted(set(retry_rows)) != retry_rows
                                    or any(type(i) is not int or not 0 <= i < len(items)
                                           for i in retry_rows)):
        raise ValueError("Invalid released retry rows")
    selected = set(retry_rows) if retry_rows is not None else None
    base_settings = Settings(**yaml.safe_load(args.config.read_text(encoding="utf-8")))
    if arm != config_arm and base_settings.architecture == config_arm:
        base_settings = replace(base_settings, architecture=arm)
    settings = replace(base_settings, api_base=args.backend)
    if settings.architecture != arm or settings.model != "openai/" + release["model_snapshot"]["model"]:
        raise RuntimeError("Only the released benchmark arm and model are authorized")
    if args.max_tokens != release["limits"]["total_model_tokens"]:
        raise RuntimeError("Budget differs from the released ceiling")
    limits = MatchedLimits(**release["limits"])
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    load_runtime(ROOT / "third_party/deepscholar-bench", ROOT / ".cache/deepscholar-overlays")

    runs_dir = args.output_root / "runs" / (pilot or settings.architecture)
    runs_dir.mkdir(parents=True, exist_ok=True)

    completed = 0
    failed = 0
    for idx, item in enumerate(shard, start=args.start):
        if selected is not None and idx not in selected:
            continue
        case_id = item["case_id"]
        run_dir = runs_dir / case_id
        outcome_file = run_dir / "outcome.json"
        if outcome_file.exists():
            prev = json.loads(outcome_file.read_text(encoding="utf-8"))
            saved = Request.from_dict(json.loads((run_dir / "request.json").read_text()))
            if saved != Request.from_dict(item["request"]):
                raise RuntimeError("Saved outcome does not match this released task")
            if prev.get("status") == "completed":
                completed += 1
                continue
            if expected_failure(run_dir, prev) or provider_interruption(run_dir, prev):
                failed += 1
                print(f"Reused task failure: {case_id}", flush=True)
                continue
            raise RuntimeError("Failed run preserved; retry requires explicit authorization: " + str(run_dir))
        if run_dir.exists():
            raise RuntimeError("Partial run preserved; do not overwrite: " + str(run_dir))
        req = Request.from_dict(item["request"])
        print(f"[{idx}/{len(items)}] Running {settings.architecture} {case_id} ({req.example_id})", flush=True)
        extra = {}
        if forced:
            replay_path = Path(phases[0]["replay_dir"]) / f"{case_id}.json"
            verify_artifact(release, replay_path)
            replay = json.loads(replay_path.read_text())
            if Request.from_dict(replay["request"]) != req:
                raise RuntimeError("Replay belongs to a different paper")
            if pilot:
                if len(replay["queries"]) != 4 or len(replay["usage"]) != 3:
                    raise RuntimeError("Pilot requires a complete frozen control")
                replay["pilot_policy"] = pilot
                extra["acquisition_only"] = True
            extra["acquisition_replay"] = replay
        result = asyncio.run(run_guarded(
            req, settings, limits,
            ROOT / "third_party/deepscholar-bench",
            ROOT / ".cache/deepscholar-overlays",
            run_dir,
            tokenizer=tokenizer,
            model_key="local",
            **extra,
        ))
        status = result.get("status")
        if status == "completed":
            completed += 1
        else:
            failed += 1
            print(f"[{idx}] FAILED {case_id}: {result.get('error')}", flush=True)
            if expected_failure(run_dir, result) or provider_interruption(run_dir, result):
                continue
            return 1

    print(json.dumps({
        "manifest": str(args.manifest),
        "architecture": settings.architecture,
        "start": args.start,
        "end": args.end,
        "completed": completed,
        "failed": failed,
    }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
