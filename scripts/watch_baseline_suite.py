"""Watch submitted Slurm jobs without retrying or modifying remote runs."""
import json
from pathlib import Path
import subprocess
import time
import os


SUITE = os.environ.get("DS_WATCH_SUITE", str(Path.cwd() / "runs/qwen35-baselines-1m-v1"))
_SSH_SOCK = os.environ.get("DS_SSH_SOCKET")
SSH = ["ssh", *(["-S", _SSH_SOCK] if _SSH_SOCK else []), "-o", "BatchMode=yes",
       "-o", "ConnectTimeout=20", os.environ.get("DS_SSH_HOST", "cluster")]
DEST = Path("results") / (Path(SUITE).name + "-monitor")
SCORE_DIRS = os.getenv("DS_WATCH_SCORE_DIRS", "score-llama score-mistral").split()


def remote(command):
    return subprocess.check_output(SSH + [command], text=True, timeout=90)


def collect(release):
    if "smoke_runs" in release:
        for row in release["smoke_runs"]:
            run = Path(row["suite"]) / "dsbench_63/runs" / row["arm"] / row["case_id"]
            for name in ("outcome.json", "profile-metrics.json"):
                source = run / name
                text = remote(f"if test -f {source}; then cat {source}; fi")
                if text.strip():
                    json.loads(text)
                    target = DEST / Path(row["suite"]).name / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(text)
        return
    for phase in release["phases"]:
        for name in ("stage-summary.json", *(f"{d}/summary.json" for d in SCORE_DIRS)):
            source = f"{SUITE}/{phase['name']}/{name}"
            text = remote(f"if test -f {source}; then cat {source}; fi")
            if text.strip():
                json.loads(text)
                target = DEST / phase["name"] / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    if os.environ.get("DS_WATCH_SMOKES") == "1":
        journal = remote(f"cat {SUITE}/smoke-submission.jsonl")
        runs = [json.loads(line) for line in journal.splitlines()]
        assert len(runs) == 3
        release = {"smoke_runs": runs}
        release_text = json.dumps(release, indent=2) + "\n"
        all_ids = [r["job_id"] for r in runs]
    else:
        release_text = remote(f"cat {SUITE}/release.json")
        journal = remote(f"cat {SUITE}/submission.jsonl")
        release = json.loads(release_text)
        all_ids = json.loads(remote(f"cat {SUITE}/all-job-ids.json"))
    jobs = [json.loads(line)["job_id"] for line in journal.splitlines()]
    assert jobs and jobs == all_ids and all(job.isdigit() for job in jobs)
    (DEST / "release.json").write_text(release_text)
    (DEST / "submission.jsonl").write_text(journal)
    previous = None
    while True:
        try:
            state = remote(f"squeue -h -j {','.join(jobs)} -o '%i %T %r'")
            if state != previous:
                print(state or "All suite jobs have left the queue.", flush=True)
                (DEST / "queue-status.txt").write_text(state)
                collect(release)
                previous = state
            if not state.strip():
                accounting = remote(
                    f"sacct -j {','.join(jobs)} --noheader --parsable2 "
                    "--format=JobID,JobName%48,State,ExitCode,Elapsed"
                )
                (DEST / "accounting.txt").write_text(accounting)
                collect(release)
                print(accounting, flush=True)
                print(f"Available summaries saved in {DEST}. No jobs were resubmitted.", flush=True)
                return
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            print(f"Monitor connection/read error (generation unchanged): {exc}", flush=True)
        time.sleep(300)


if __name__ == "__main__":
    main()
