"""Validate the selected platform's locked distributions without network access."""
import importlib.metadata
import json
import sys
from packaging.requirements import Requirement

LOTUS_COMMIT = "aa81339c813e828bc2e4f51d4209a853c81ce7a2"
QWEN_SNAPSHOT = "b968826d9c46dd6066d109eabc6255188de91218"
QWEN_TOKENIZER_SHA256 = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"

def lock_path():
    from pathlib import Path
    if sys.platform not in {"linux", "darwin"}:
        raise RuntimeError("Only Linux and macOS runtime locks are available")
    return Path(__file__).with_name(
        "requirements-linux.lock" if sys.platform == "linux" else "requirements-macos.lock"
    )


def verify_environment(lock):
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("This integration lock targets Python 3.12")
    versions = {}
    for line in lock.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        req = Requirement(line)
        if req.marker and not req.marker.evaluate():
            continue
        dist = importlib.metadata.distribution(req.name)
        if req.specifier and dist.version not in req.specifier:
            raise RuntimeError(f"Installed {req.name} does not match the lock")
        if req.name == "lotus-ai":
            direct = json.loads(dist.read_text("direct_url.json") or "{}")
            if direct.get("vcs_info", {}).get("commit_id") != LOTUS_COMMIT:
                raise RuntimeError("LOTUS installation does not match the pinned Git commit")
        if req.name == "torch" and req.url and "+cpu" not in dist.version:
            raise RuntimeError("Linux runtime requires the locked CPU-only torch wheel")
        versions[req.name] = dist.version
    return {"python": sys.version, "versions": versions, "lotus_commit": LOTUS_COMMIT}
