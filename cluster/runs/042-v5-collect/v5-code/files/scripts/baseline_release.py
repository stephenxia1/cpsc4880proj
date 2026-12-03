"""Integrity checks shared by baseline generation, scoring, and queue gates."""
import hashlib
import json
import os
from pathlib import Path

from experiments.deepscholar_baseline.budget import GuardError
from scripts.run_qwen35_case import verify_release


def released_arm(release):
    arm = release.get("architecture", "deepscholar")
    if arm not in {"deepscholar", "planner_tools", "planner_search_hop", "planner_search_read",
                   "planner_augmented_hop", "postfilter_hop", "facet_mot", "facet_mot_outline",
                   "facet_mot_v2", "facet_mot_v3", "facet_mot_v4", "facet_mot_v4_no_outline", "facet_mot_v5", "simple"}:
        raise GuardError("Unexpected released benchmark arm")
    return arm


def load_release():
    root = Path(os.environ["DS_ROOT"])
    release = Path(os.environ["DS_SUITE_RELEASE"])
    expected = os.environ["DS_SUITE_SHA256"]
    if hashlib.sha256(release.read_bytes()).hexdigest() != expected:
        raise GuardError("Baseline suite release changed")
    manifest = json.loads(release.read_text())
    snapshot = verify_release(root, manifest)
    return manifest, snapshot


def verify_artifact(manifest, path):
    path = Path(path)
    digest = manifest["artifact_sha256"].get(str(path))
    if digest is None or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise GuardError("Dataset artifact changed or outside release: " + str(path))
