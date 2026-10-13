"""scripts/slurm/generate.sbatch end to end under bash, with fake vLLM, MCP and runner.

The fakes answer /health on the port they are given and record how they were started, so
this checks the job's orchestration: which models start on which GPUs, tensor parallelism,
the URLs the runs receive, PARALLEL mode, and the too-many-models guard.
"""

import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(BASH is None or "System32" in (BASH or ""), reason="needs a POSIX bash (Git Bash or Linux)")

HEALTH_SERVER = textwrap.dedent("""
    import http.server, sys
    port = int(sys.argv[sys.argv.index("--port") + 1])
    class Health(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/health" else 404)
            self.end_headers()
        def log_message(self, *args):
            pass
    http.server.HTTPServer(("127.0.0.1", port), Health).serve_forever()
""")

FAKE_VLLM = textwrap.dedent("""\
    #!/bin/bash
    args=("$@"); port=""; tp=""
    for ((i = 0; i < ${#args[@]}; i++)); do
      case "${args[$i]}" in
        --port) port=${args[$((i + 1))]} ;;
        --tensor-parallel-size) tp=${args[$((i + 1))]} ;;
      esac
    done
    echo "VLLM $2 cuda=$CUDA_VISIBLE_DEVICES tp=$tp" >> "$FAKE_LOG"
    exec "$REAL_PY" "$FAKE_DIR/health.py" --port "$port"
""")

FAKE_PY = textwrap.dedent("""\
    #!/bin/bash
    if [ "$1" = -m ] && [ "$2" = mot.run ]; then
      echo "RUN ${*:3} | drtulu=${MOT_DRTULU_URL:-} qwen3=${MOT_QWEN3_URL:-} mcp=${MOT_MCP_PORT:-}" >> "$FAKE_LOG"
      exit 0
    fi
    if [ "$1" = -m ] && [ "$2" = mot.mcp_server ]; then
      echo "MCP" >> "$FAKE_LOG"
      exec "$REAL_PY" "$FAKE_DIR/health.py" "${@:3}"
    fi
    exec "$REAL_PY" "$@"
""")


def run_job(tmp_path, runs, gpus, parallel=False, job_id="1"):
    fakes = tmp_path / "fakes"
    fakes.mkdir(exist_ok=True)
    (fakes / "health.py").write_text(HEALTH_SERVER)
    for name, body in (("vllm", FAKE_VLLM), ("python", FAKE_PY)):
        (fakes / name).write_text(body, newline="\n")
        (fakes / name).chmod(0o755)
    log = tmp_path / f"job{job_id}.log"
    log.write_text("")
    env = {
        **os.environ,
        "SLURM_SUBMIT_DIR": str(REPO), "SLURM_JOB_ID": f"test{job_id}", "CUDA_VISIBLE_DEVICES": gpus,
        "RUNS": runs, "PARALLEL": "1" if parallel else "0",
        "MOT_PY": str(fakes / "python"), "VLLM_BIN": str(fakes), "MOT_SKIP_PREFLIGHT": "1",
        "MOT_LOG_ROOT": str(tmp_path / "logs"), "MOT_DATA": str(tmp_path / "data"),
        "MOT_VLLM_STARTUP_S": "60", "FAKE_LOG": str(log), "FAKE_DIR": str(fakes), "REAL_PY": sys.executable,
    }
    proc = subprocess.run([BASH, "scripts/slurm/generate.sbatch"], cwd=REPO, env=env,
                          capture_output=True, text=True, timeout=180)
    return proc, log.read_text().splitlines()


def test_two_models_get_one_gpu_each_and_parallel_runs_see_both(tmp_path):
    proc, log = run_job(tmp_path, "drtulu:researchqa:0 qwen3:researchqa:1", "0,1", parallel=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "VLLM rl-research/DR-Tulu-8B cuda=0 tp=1" in log
    assert "VLLM Qwen/Qwen3-8B cuda=1 tp=1" in log
    runs = [l for l in log if l.startswith("RUN")]
    assert len(runs) == 2
    assert any("configs/systems/drtulu.yaml --benchmark researchqa --replicate 0" in r for r in runs)
    for r in runs:
        assert "drtulu=http://127.0.0.1:" in r and "qwen3=http://127.0.0.1:" in r and "mcp=" in r


def test_one_model_spans_both_gpus(tmp_path):
    proc, log = run_job(tmp_path, "mot_qwen3:researchqa_dev:0", "0,1", job_id="2")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert [l for l in log if l.startswith("VLLM")] == ["VLLM Qwen/Qwen3-8B cuda=0,1 tp=2"]


def test_api_only_config_needs_no_gpu(tmp_path):
    proc, log = run_job(tmp_path, "debug_openai:researchqa:0", "", job_id="3")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert not [l for l in log if l.startswith("VLLM")] and "MCP" in log
    assert any(l.startswith("RUN") for l in log)


def test_too_many_models_for_the_gpus_fails_before_starting(tmp_path):
    proc, log = run_job(tmp_path, "drtulu:researchqa:0 mot_qwen3_4b:researchqa:0", "0,1", job_id="4")
    assert proc.returncode == 1
    assert "need 3 models" in proc.stderr and not [l for l in log if l.startswith("VLLM")]


def test_driver_runs_a_plan_submitting_each_job_after_the_last(tmp_path):
    """driver.sbatch with fake Slurm commands: jobs go out in plan order with their settings."""
    if sys.platform == "win32":
        pytest.skip("fake Slurm commands are POSIX scripts")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "sbatch.log"
    (bin_dir / "sbatch").write_text(textwrap.dedent(f"""\
        #!/bin/bash
        n=$(cat {tmp_path}/id 2>/dev/null || echo 100); n=$((n+1)); echo $n > {tmp_path}/id
        echo "$n $* RUNS=${{RUNS:-}} RUN_IDS=${{RUN_IDS:-}}" >> {log}
        echo $n
        """))
    (bin_dir / "squeue").write_text("#!/bin/bash\ntrue\n")  # every job has already left the queue
    (bin_dir / "sacct").write_text("#!/bin/bash\necho COMPLETED\n")
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    plan = tmp_path / "plan.sh"
    plan.write_text(textwrap.dedent("""\
        A=$(submit RUNS="x:y:0" sbatch --parsable --begin="$(after_reset)" scripts/slurm/generate.sbatch)
        wait_done "$A"
        B=$(submit RUN_IDS="y__x__r0" sbatch --parsable --dependency=afterok:"$A" scripts/slurm/score.sbatch)
        """))
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "PLAN": str(plan), "SLURM_SUBMIT_DIR": str(REPO)}
    out = subprocess.run([BASH, "scripts/slurm/driver.sbatch"], cwd=REPO, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    lines = log.read_text().splitlines()
    assert lines[0].startswith("101 --parsable --begin=") and "RUNS=x:y:0" in lines[0]
    assert lines[0].split("--begin=")[1].split()[0] in ("now", "20:05")
    assert lines[1].startswith("102 --parsable --dependency=afterok:101") and "RUN_IDS=y__x__r0" in lines[1]
    assert "job 101: COMPLETED" in out.stdout + out.stderr and "plan done" in out.stdout
