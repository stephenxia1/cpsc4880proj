import hashlib

import pytest

from experiments.deepscholar_baseline.budget import GuardError
from scripts.run_qwen35_case import MODEL, REVISION, verify_release


@pytest.fixture
def release(tmp_path):
    snapshot = tmp_path / REVISION
    snapshot.mkdir()
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (snapshot / name).write_text("{}")
    (tmp_path / "runner.py").write_text("# fixture")
    kernel = tmp_path / "kernel.so"
    kernel.write_bytes(b"fixture kernel")
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = {
        "orchestration_sha256": {"runner.py": digest(tmp_path / "runner.py")},
        "model_snapshot": {
            "model": MODEL, "revision": REVISION, "snapshot": str(snapshot),
            "metadata_sha256": {p.name: digest(p) for p in snapshot.iterdir()},
        },
        "kernel_preflight": {"status": "compiled", "library": str(kernel),
                             "library_sha256": digest(kernel)},
    }
    return tmp_path, manifest, snapshot


def test_release_accepts_exact_model_metadata_and_build(release):
    root, manifest, snapshot = release
    assert verify_release(root, manifest) == snapshot


@pytest.mark.parametrize("target", ["code", "metadata", "model", "kernel"])
def test_release_rejects_changed_inputs(release, target):
    root, manifest, snapshot = release
    if target == "code":
        (root / "runner.py").write_text("# changed")
    elif target == "metadata":
        (snapshot / "tokenizer.json").write_text("changed")
    elif target == "kernel":
        (root / "kernel.so").write_bytes(b"changed")
    else:
        manifest["model_snapshot"]["model"] = "different-model"
    with pytest.raises(GuardError):
        verify_release(root, manifest)
