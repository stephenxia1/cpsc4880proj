import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..policy import OPEN, ToolPolicy


@dataclass
class Item:
    id: str
    problem: str
    # Passed to the system as DR Tulu's dataset_name, which picks the answer instructions
    # appended to the question (short_form, long_form or none).
    dataset_name: str
    policy: ToolPolicy = OPEN
    original: Dict[str, Any] = field(default_factory=dict)  # saved as original_data


class Benchmark:
    name: str = ""
    tool_mode: str = "default"  # "arxiv" restricts paper and web search to arXiv

    def load(self) -> List[Item]:
        raise NotImplementedError

    def score(self, run_dir: Path, retry_failed: bool = False) -> Dict[str, Any]:
        """Run the official scorer on run_dir/outputs.jsonl and return headline metrics."""
        raise NotImplementedError


def read_outputs(run_dir: Path) -> List[Dict[str, Any]]:
    """outputs.jsonl rows, last row per example_id winning (reruns append)."""
    rows: Dict[str, Dict[str, Any]] = {}
    path = run_dir / "outputs.jsonl"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    rows[row["example_id"]] = row
    return list(rows.values())


def source_lookup(row: Dict[str, Any]):
    sources = row.get("sources") or {}
    return lambda sid: sources.get(sid.strip())


def run_checked(cmd: List[str], cwd: Path, log_path: Optional[Path] = None, env: Optional[Dict[str, str]] = None) -> None:
    """Run an official scorer, teeing its output to a log file, and fail loudly."""
    print("$", " ".join(str(c) for c in cmd), f"(in {cwd})", flush=True)
    if log_path is None:
        subprocess.run([str(c) for c in cmd], cwd=cwd, check=True, env=env)
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [str(c) for c in cmd], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", env=env,
        )
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
        if proc.wait() != 0:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
