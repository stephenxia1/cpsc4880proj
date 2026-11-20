"""Citation-hop depth sweep on one Modal GPU: generation, then the local judges.

Modal stands in for the Bouchet allocation. Each step mirrors the Slurm scripts:
generation follows scripts/slurm/deepscholar_profile.sbatch (vLLM 0.19.1 serving the
pinned Qwen3-8B snapshot with the same flags, then `launch check`, `provider-check` and
`execute` per frozen bundle). Judging follows scripts/slurm/deepscholar_quality.sbatch
(one vLLM judge server at a time, `phi4 judge` over every arm). The harness code inside
the container is this repository's committed HEAD, so `launch check` verifies it against
each bundle's frozen code hashes.

    modal run scripts/modal/hop_sweep.py                       # generate, then judge
    modal run scripts/modal/hop_sweep.py --stage judge         # re-judge saved answers

Needs MODAL_TOKEN_ID / MODAL_TOKEN_SECRET. Citation-graph lookups use the S2_API_KEY in
the Modal secret named by CPSC4880_S2_SECRET when that variable is set locally; otherwise
they run unkeyed (DS_ALLOW_UNKEYED_S2=yes), which outcome.json records.
Artifacts land in results/<sweep>/ locally and in the Modal volume cpsc4880-deepscholar-runs.
"""
import io
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tarfile
import time

import modal

SWEEP = "matched-300k-hop-v1"
ARMS = ["deepscholar", "simple", "mot", "mot_no_specialization",
        "mot_hop_d1", "mot_hop_d2", "mot_hop_d3"]
DS_PIN = "c95413b3b2f3255b461b90d0ce650f685ae2d1ff"
DRTULU_PIN = "9d7b0371c085e9311ddec483ed39768c0bd9fe99"
QWEN = "Qwen/Qwen3-8B"
QWEN_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
# Same pins as experiments/deepscholar_quality/phi4.py REVISIONS.
JUDGES = {
    QWEN: QWEN_REVISION,
    "microsoft/phi-4": "2db69c1c3e91a05d2c64a3185acfbaf36f744e25",
    "AtlaAI/Selene-1-Mini-Llama-3.1-8B": "427792f1c3e2073cb7da216924fd884b1ba496e0",
    "mistralai/Mistral-Small-24B-Instruct-2501": "9527884be6e5616bdd54de542f9ae13384489724",
}
RESEARCHQA = ("realliyifei/ResearchQA", "87cdd81df0c5ea96de293859233e8e64dac3d168")
GPU = "H100"
LOCAL = Path(__file__).resolve().parents[2]
KEEP_OUT = ("model-trace.RESTRICTED.jsonl", "resource-journal.jsonl")  # large; stay in the volume

app = modal.App("cpsc4880-deepscholar-hop-sweep")
hf_cache = modal.Volume.from_name("cpsc4880-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("cpsc4880-deepscholar-runs", create_if_missing=True)
S2_SECRET = os.environ.get("CPSC4880_S2_SECRET")


def _clone(url, pin, dest):
    return (f"git clone --filter=blob:none --no-checkout {url} {dest} && "
            f"git -C {dest} fetch --depth 1 origin {pin} && git -C {dest} checkout --detach {pin}")


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl")
    .pip_install("uv")
    .run_commands(
        "uv venv /opt/vllm --python 3.12",
        "uv pip install --python /opt/vllm/bin/python vllm==0.19.1 huggingface_hub",
        "uv venv /opt/harness --python 3.12",
    )
    .add_local_file(LOCAL / "experiments/deepscholar_baseline/requirements-linux.lock",
                    "/opt/requirements-linux.lock", copy=True)
    .run_commands(
        "uv pip sync --python /opt/harness/bin/python /opt/requirements-linux.lock",
        "uv pip install --python /opt/harness/bin/python --target /opt/judge-deps retry==0.9.2",
        _clone("https://github.com/guestrin-lab/deepscholar-bench.git", DS_PIN, "/opt/deepscholar-bench"),
        _clone("https://github.com/rlresearch/dr-tulu.git", DRTULU_PIN, "/opt/dr-tulu"),
    )
)


def _unpack(repo_tgz):
    repo = Path("/work/repo")
    if repo.exists():
        shutil.rmtree(repo)
    repo.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(repo_tgz), mode="r:gz") as tar:
        tar.extractall(repo, filter="data")
    (repo / "third_party").mkdir()
    (repo / "third_party/deepscholar-bench").symlink_to("/opt/deepscholar-bench")
    (repo / "third_party/dr-tulu").symlink_to("/opt/dr-tulu")
    return repo


def _snapshot(model, revision, **patterns):
    code = ("import sys; from huggingface_hub import snapshot_download as s; "
            "print(s(sys.argv[1], revision=sys.argv[2], cache_dir='/hf/hub', max_workers=8, "
            "**__import__('json').loads(sys.argv[3])))")
    path = subprocess.check_output(["/opt/vllm/bin/python", "-c", code, model, revision,
                                    json.dumps(patterns)], text=True).strip().splitlines()[-1]
    hf_cache.commit()
    snapshot = Path(path)
    if snapshot.name != revision or not list(snapshot.glob("*.safetensors")):
        raise RuntimeError(f"Missing pinned weights for {model}")
    return snapshot


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class VLLM:
    def __init__(self, snapshot, served, args, log):
        self.cmd = ["/opt/vllm/bin/vllm", "serve", str(snapshot), "--served-model-name", served,
                    "--host", "127.0.0.1", *args]
        self.log = log

    def __enter__(self):
        self.port = _port()
        self.proc = subprocess.Popen([*self.cmd, "--port", str(self.port)],
                                     stdout=open(self.log, "w"), stderr=subprocess.STDOUT)
        for _ in range(240):
            if self.proc.poll() is not None:
                raise RuntimeError("vLLM exited: " + Path(self.log).read_text()[-3000:])
            if subprocess.run(["curl", "-fsS", "--max-time", "2", f"http://127.0.0.1:{self.port}/health"],
                              capture_output=True).returncode == 0:
                return self
            time.sleep(5)
        raise RuntimeError("vLLM did not become ready")

    def __exit__(self, *exc):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def _env(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("MODAL_TOKEN")}
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", LITELLM_LOCAL_MODEL_COST_MAP="True",
               OPENAI_AGENTS_DISABLE_TRACING="1", DO_NOT_TRACK="1", **extra)
    return env


def _run(cmd, cwd, env, log):
    with open(log, "a") as f:
        f.write("$ " + " ".join(map(str, cmd)) + "\n")
        f.flush()
        return subprocess.run(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode


def _pack(folder):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for path in sorted(Path(folder).rglob("*")):
            if path.is_file() and path.name not in KEEP_OUT:
                tar.add(path, arcname=str(path.relative_to(folder)))
    return buffer.getvalue()


def _gpu():
    return subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()


@app.function(image=image, gpu=GPU, timeout=3 * 3600, volumes={"/hf": hf_cache, "/runs": runs},
              secrets=[modal.Secret.from_name(S2_SECRET)] if S2_SECRET else [])
def generate(repo_tgz: bytes, arms: list, sweep: str = SWEEP):
    repo = _unpack(repo_tgz)
    py = "/opt/harness/bin/python"
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    base = Path("/runs") / sweep / stamp
    base.mkdir(parents=True)
    log = base / "driver.log"
    vllm_version = subprocess.check_output(
        ["/opt/vllm/bin/python", "-c", "import importlib.metadata as m; print(m.version('vllm'))"],
        text=True).strip()
    if vllm_version != "0.19.1":
        raise RuntimeError(f"Expected vLLM 0.19.1, found {vllm_version}")
    snapshot = _snapshot(QWEN, QWEN_REVISION, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    # The Modal container is the allocation; record its task id where execute expects Slurm's.
    env = _env(SLURM_JOB_ID="modal-" + os.environ.get("MODAL_TASK_ID", "unknown"))
    if not env.get("S2_API_KEY"):
        env["DS_ALLOW_UNKEYED_S2"] = "yes"
    result = {"sweep": sweep, "stamp": stamp, "gpu": _gpu(), "vllm": vllm_version,
              "model_snapshot": snapshot.name, "s2_keyed": bool(env.get("S2_API_KEY")),
              "allocation": env["SLURM_JOB_ID"], "arms": {}}
    with VLLM(snapshot, QWEN, ["--max-model-len", "40960", "--dtype", "auto",
                               "--gpu-memory-utilization", "0.85"], base / "vllm-generation.log") as server:
        for arm in arms:
            bundle = repo / "releases" / f"{sweep}-{arm}"
            out = base / arm
            steps = {}
            started = time.time()
            steps["check"] = _run([py, "-m", "experiments.deepscholar_baseline.launch", "check",
                                   "--bundle", bundle], repo, env, log)
            if steps["check"] == 0:
                steps["provider_check"] = _run(
                    [py, "-m", "experiments.deepscholar_baseline.launch", "provider-check",
                     "--bundle", bundle, "--output", f"{out}.provider-preflight.json"], repo, env, log)
            if steps.get("provider_check") == 0:
                steps["execute"] = _run(
                    [py, "-m", "experiments.deepscholar_baseline.launch", "execute",
                     "--bundle", bundle, "--output", out, "--tokenizer", snapshot / "tokenizer.json",
                     "--provider-preflight", f"{out}.provider-preflight.json",
                     "--backend", f"http://127.0.0.1:{server.port}/v1", "--authorize-live"], repo, env, log)
            outcome = out / "outcome.json"
            if outcome.exists() and json.loads(outcome.read_text())["status"] == "completed":
                steps["export"] = _run([py, "-c", "import sys; from pathlib import Path; "
                                        "from experiments.deepscholar_baseline.exports import export; "
                                        "export(Path(sys.argv[1]), Path(sys.argv[2]))",
                                        out, out / "export"], repo, env, log)
            preflight = Path(f"{out}.provider-preflight.json")
            if preflight.exists():
                out.mkdir(exist_ok=True)
                shutil.copy(preflight, out / "provider-preflight.json")
            result["arms"][arm] = {"steps": steps, "seconds": round(time.time() - started, 1),
                                   "artifacts": _pack(out) if out.exists() else None}
            runs.commit()
    result["driver_log_tail"] = log.read_text()[-20000:]
    runs.commit()
    return result


@app.function(image=image, gpu=GPU, timeout=3 * 3600, volumes={"/hf": hf_cache, "/runs": runs})
def judge(repo_tgz: bytes, answers: dict, judges: list, sweep: str = SWEEP):
    repo = _unpack(repo_tgz)
    py = "/opt/harness/bin/python"
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    base = Path("/runs") / sweep / f"judge-{stamp}"
    base.mkdir(parents=True)
    log = base / "driver.log"
    rubric = subprocess.check_output(["/opt/vllm/bin/python", "-c",
        "import sys; from huggingface_hub import hf_hub_download as d; "
        "print(d(sys.argv[1], 'valid.json', repo_type='dataset', revision=sys.argv[2], cache_dir='/hf/hub'))",
        *RESEARCHQA], text=True).strip().splitlines()[-1]
    exports = []
    for arm, line in answers.items():
        folder = base / "exports" / arm
        folder.mkdir(parents=True)
        (folder / "outputs.jsonl").write_text(line.strip() + "\n")
        exports += ["--export", f"{arm}={folder}"]
    root = base / "quality-root"
    env = _env(PYTHONPATH=f"/opt/judge-deps:{repo}")
    if _run([py, "-m", "experiments.deepscholar_quality.build_root", "--scorer-dir",
             "/opt/dr-tulu/agent/evaluation/research_qa_eval", "--rubric", rubric,
             *exports, "--output", root], repo, env, log):
        raise RuntimeError("Could not build the judge root: " + log.read_text()[-3000:])
    result = {"stamp": stamp, "gpu": _gpu(), "status": json.loads((root / "quality-status.json").read_text()),
              "judges": {}}
    for model in judges:
        slug = model.replace("/", "__")
        snapshot = _snapshot(model, JUDGES[model],
                             allow_patterns=["*.json", "*.safetensors", "*.model", "*.tiktoken", "*.txt"],
                             ignore_patterns=["consolidated.safetensors"])
        extra = ["--tokenizer-mode", "mistral"] if model.startswith("mistralai/") else []
        output = base / f"score-{slug}"
        with VLLM(snapshot, model, [*extra, "--max-model-len", "16384", "--dtype", "bfloat16",
                                    "--gpu-memory-utilization", "0.85"], base / f"vllm-{slug}.log") as server:
            code = _run([py, "-m", "experiments.deepscholar_quality.phi4", "judge", "--root", root,
                         "--base", f"http://127.0.0.1:{server.port}/v1", "--output", output,
                         "--model-name", model], repo, env, log)
        files = {p.name: p.read_text() for p in output.glob("*") if p.is_file()} if output.exists() else {}
        result["judges"][model] = {"exit": code, "files": files}
        runs.commit()
    result["driver_log_tail"] = log.read_text()[-20000:]
    runs.commit()
    return result


def _repo_archive():
    dirty = subprocess.check_output(["git", "-C", LOCAL, "status", "--porcelain", "--", "experiments",
                                     "mot", "configs", "scripts", "releases"], text=True)
    if dirty.strip():
        raise SystemExit("Commit harness/config/bundle changes first; the container runs HEAD:\n" + dirty)
    return subprocess.check_output(["git", "-C", LOCAL, "archive", "--format=tar.gz", "HEAD", "--",
                                    "experiments", "mot", "configs", "scripts", "releases",
                                    "pyproject.toml"])


@app.local_entrypoint()
def main(stage: str = "all", arms: str = ",".join(ARMS), judges: str = ",".join(JUDGES),
         sweep: str = SWEEP):
    repo_tgz = _repo_archive()
    out = LOCAL / "results" / sweep
    out.mkdir(parents=True, exist_ok=True)
    arm_list = [a for a in arms.split(",") if a]
    if stage in {"all", "generate"}:
        result = generate.remote(repo_tgz, arm_list, sweep)
        gen_dir = out / f"generation-{result['stamp']}"
        gen_dir.mkdir()
        for arm, info in result["arms"].items():
            if info["artifacts"]:
                with tarfile.open(fileobj=io.BytesIO(info["artifacts"]), mode="r:gz") as tar:
                    tar.extractall(gen_dir / arm, filter="data")
            info["artifacts"] = bool(info["artifacts"])
        (gen_dir / "generation.json").write_text(json.dumps(result, indent=2) + "\n")
        latest = out / "latest-generation"
        latest.unlink(missing_ok=True)
        latest.symlink_to(gen_dir.name)
        print(json.dumps({arm: info["steps"] for arm, info in result["arms"].items()}, indent=2))
    if stage in {"all", "judge"}:
        gen_dir = out / "latest-generation"
        answers = {}
        for arm in arm_list:
            exported = gen_dir / arm / "export" / "outputs.jsonl"
            if exported.exists():
                answers[arm] = exported.read_text()
        if not answers:
            raise SystemExit("No completed, exported answers to judge.")
        result = judge.remote(repo_tgz, answers, [j for j in judges.split(",") if j], sweep)
        judge_dir = out / f"judge-{result['stamp']}"
        judge_dir.mkdir()
        for model, info in result["judges"].items():
            folder = judge_dir / model.replace("/", "__")
            folder.mkdir()
            for name, text in info["files"].items():
                (folder / name).write_text(text)
            info["files"] = sorted(info["files"])
        (judge_dir / "judge.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({m: i["exit"] for m, i in result["judges"].items()}, indent=2))
