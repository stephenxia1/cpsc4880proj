"""Compile the exact failing H200 kernel before allocating model GPUs."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(os.environ["DS_ROOT"])
OUTPUT = Path(os.environ["DS_COMPAT_OUTPUT"])
manifest = json.loads(Path(os.environ["DS_COMPAT_RELEASE"]).read_text())
for name, digest in manifest["code_sha256"].items():
    if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
        raise RuntimeError("Pinned code changed: " + name)

from flashinfer.jit.gdn import gen_gdn_prefill_sm90_module

spec = gen_gdn_prefill_sm90_module()
marker = OUTPUT / "kernel-preflight.json"
if sys.argv[1:] == ["build"]:
    spec.build(verbose=True)
    if not spec.is_compiled:
        raise RuntimeError("Kernel build produced no library")
    result = {
        "status": "compiled", "scope": "CPU cross-compilation only; GPU execution not yet tested",
        "library": str(spec.jit_library_path),
        "library_sha256": hashlib.sha256(spec.jit_library_path.read_bytes()).hexdigest(),
        "cuda_arch": os.environ["FLASHINFER_CUDA_ARCH_LIST"],
    }
    marker.write_text(json.dumps(result, indent=2) + "\n")
elif sys.argv[1:] == ["check"]:
    result = json.loads(marker.read_text())
    if (not spec.is_compiled or result["library"] != str(spec.jit_library_path)
            or result["library_sha256"] != hashlib.sha256(spec.jit_library_path.read_bytes()).hexdigest()):
        raise RuntimeError("GPU job cannot find the precompiled kernel")
else:
    raise ValueError("Expected build or check")
print(json.dumps(result), flush=True)
