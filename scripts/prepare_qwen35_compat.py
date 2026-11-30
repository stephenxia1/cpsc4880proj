"""Download one pinned model to scratch, then submit one compatibility allocation."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

from huggingface_hub import snapshot_download

MODEL = "Qwen/Qwen3.5-122B-A10B"
REVISION = "dc4d348443bc740c68e2d77492492c11606384d5"
ROOT = Path(os.environ["DS_ROOT"])
CACHE = Path("/nfs/roberts/scratch/cpsc4880/cpsc4880_hyx2/qwen35-research/hf/hub")
RELEASE = Path(os.environ.get(
    "DS_COMPAT_RELEASE", str(ROOT / "releases/qwen35-compat-v1/manifest.json")))


def main():
    manifest = json.loads(RELEASE.read_text())
    for name, expected in manifest["code_sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError("Compatibility code changed: " + name)
    snapshot = Path(snapshot_download(
        MODEL, revision=REVISION, cache_dir=str(CACHE), max_workers=4,
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"],
    ))
    weights = list(snapshot.glob("*.safetensors"))
    if snapshot.name != REVISION or len(weights) != 39:
        raise RuntimeError("Incomplete or unexpected model snapshot")
    preparation = {
        "model": MODEL, "revision": REVISION, "snapshot": str(snapshot),
        "weight_bytes": sum(p.stat().st_size for p in weights),
        "metadata_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in snapshot.iterdir() if p.suffix in {".json", ".jinja", ".txt"}},
        "compatibility_only": True,
    }
    output = ROOT / "results/qwen35-compat-v1"
    output.mkdir(exist_ok=False)
    (output / "preparation.json").write_text(json.dumps(preparation, indent=2) + "\n")
    if os.environ.get("DS_DOWNLOAD_ONLY") == "yes":
        print("Pinned model downloaded and verified; CPU allocation can now end.", flush=True)
        return
    env = dict(os.environ, DS_MODEL_SNAPSHOT=str(snapshot))
    # sbatch --wait is the background watcher, not an automatic resubmission loop.
    with (output / "submission.txt").open("x", buffering=1) as log:
        result = subprocess.run(
            ["sbatch", "--wait", "--parsable", "scripts/slurm/qwen35_compat.sbatch"],
            cwd=ROOT, env=env, text=True, stdout=log, stderr=subprocess.STDOUT,
        )
    print((output / "submission.txt").read_text(), flush=True)
    summary = output / "summary.json"
    if summary.exists():
        print(summary.read_text(), flush=True)
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
