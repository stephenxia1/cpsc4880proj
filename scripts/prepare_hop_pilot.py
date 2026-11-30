"""Prepare the paired pilot release from hash-pinned shared prefixes."""
import collections
import csv
import hashlib
import json
from pathlib import Path
import sys

from experiments.deepscholar_baseline.integration import Request
from experiments.deepscholar_baseline.launch import sha
from scripts.baseline_release import verify_artifact
from scripts.prepare_dsbench_replay import freeze
from scripts.run_qwen35_case import verify_release


def main(dataset):
    root = Path.cwd()
    suite = root.parent
    base = suite.parent
    parent = base / "qwen35-augmented-hop-v1/release.json"
    prefix_root = base / "qwen35-forced-ablation-v1"
    prefix_release = json.loads((prefix_root / "full-hop/release.json").read_text())
    release = json.loads(parent.read_text())
    phase, = release["phases"]
    manifest = Path(phase["manifest"])
    verify_artifact(release, manifest)
    items = json.loads(manifest.read_text())
    papers = list(csv.DictReader(dataset.open()))
    groups = collections.defaultdict(list)
    for i, item in enumerate(items):
        assert item["case_id"] == f"q{i:02d}" and item["request"]["example_id"] == papers[i]["arxiv_id"]
        groups[papers[i]["categories"].split(",")[0].split()[0]].append(i)
    for rows in groups.values():
        rows.sort(key=lambda i: hashlib.sha256(f"hop-fallback-pilot-v1:{i}".encode()).hexdigest())
    selected, excluded, refreshed = [], {}, []
    artifacts = {str(manifest): sha(manifest)}
    replay_dir = suite / "pilot-replay"
    replay_dir.mkdir(mode=0o700, exist_ok=False)
    while len(selected) < 12 and any(groups.values()):
        for group in sorted(groups):
            while groups[group] and len(selected) < 12:
                i = groups[group].pop(0)
                q = f"q{i:02d}"
                prefix = prefix_root / "replay" / f"{q}.json"
                verify_artifact(prefix_release, prefix)
                run = (base / "qwen35-planner-tools-1m-dsbench-v2" if i != 6 else
                       prefix_root / "smoke-q06-control") / "dsbench_63/runs/planner_tools" / q
                try:
                    replay = freeze(run, suite / "arxiv-transport", release["limits"], include_final=True,
                                    frozen_prefix=json.loads(prefix.read_text()))
                except (ValueError, FileNotFoundError, KeyError, StopIteration) as exc:
                    excluded[q] = str(exc)
                    continue
                assert Request.from_dict(replay["request"]) == Request.from_dict(items[i]["request"])
                path = replay_dir / f"{q}.json"
                path.write_text(json.dumps(replay))
                artifacts[str(path)] = sha(path)
                selected.append(i)
                if replay["final_search_cache_refreshed"]:
                    refreshed.append(q)
                break
    assert len(selected) == 12, (selected, excluded)
    selected.sort()
    changed = {
        *(f"experiments/deepscholar_baseline/{x}.py" for x in
          ("augmented_hop", "planner_tools", "budget", "comparison", "integration", "runtime")),
        *(f"scripts/{x}" for x in ("run_baseline_shard.py", "prepare_dsbench_replay.py",
                                  "build_hop_pilot_review.py", "prepare_hop_pilot.py",
                                  "slurm/qwen35_baseline_shard.sbatch")),
    }
    old = release["orchestration_sha256"]
    for path, digest in old.items():
        assert path in changed or sha(root / path) == digest, path
    release["orchestration_sha256"] = {p: sha(root / p) for p in sorted(set(old) | changed)}
    phase.update(retry_rows=selected, pilot_policies=["search", "hop_fallback"], replay_dir=str(replay_dir),
                 generation_ranges=[[min(selected), max(selected) + 1]], walltime="02:00:00")
    release.update(suite=suite.name, output_root=str(suite), artifact_sha256=artifacts,
                   parent_release_sha256=sha(parent), max_concurrent_generation_instances=1,
                   archive_exclusions=excluded, final_search_cache_refreshed=refreshed,
                   scope="12 paired acquisition-only cases; frozen shared prefix, no report generation.")
    verify_release(root, release)
    with (suite / "release.json").open("x") as f:
        json.dump(release, f, indent=2)
    print("Pilot rows:", selected, "Refreshed final-search snapshots:", refreshed)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
