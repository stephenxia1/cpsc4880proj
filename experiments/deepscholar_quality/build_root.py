"""Assemble a judge input root (see phi4.py) from exported ResearchQA runs.

The root holds the pinned DR Tulu scorer, the ONE approved development rubric, each arm's
exported outputs.jsonl and a status file binding them by SHA-256. Generation never reads
this root; it is built after answers exist.

    python -m experiments.deepscholar_quality.build_root --scorer-dir <dr-tulu>/agent/evaluation/research_qa_eval \
        --rubric valid.json --export mot=<export-dir> --export mot_hop_d1=<export-dir> --output <root>
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from .phi4 import ORIGINAL_ID

SCORER_SHA256 = "b918aaeff1063ec148f60a57e1c32185f47d1c5e02e4cc5e5c014db50fd82e3a"
# rubric_sha256 recorded by the matched-300k v1-v3 judge summaries.
RECORDED_RUBRIC_SHA256 = "250cfe8da81ba7ba484bb32276908014630aa27303abfde31f8ea6262735539d"
VENDOR = Path("vendor/dr-tulu/agent/evaluation/research_qa_eval")


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def rubric_file(rows, original_id=ORIGINAL_ID):
    """The one approved rubric row, serialized like earlier runs' file when possible.

    Returns (bytes, matches_recorded); matches_recorded is None for questions other than the
    v1-v3 battery question, whose rubric hash is the only one recorded."""
    matches = [row for row in rows if row.get("id") == original_id]
    if len(matches) != 1:
        raise ValueError("Expected exactly one approved development rubric row")
    candidates = []
    for kwargs in ({}, {"indent": 2}, {"indent": 4}, {"ensure_ascii": False},
                   {"indent": 2, "ensure_ascii": False}, {"indent": 4, "ensure_ascii": False}):
        text = json.dumps(matches, **kwargs)
        candidates += [text.encode(), (text + "\n").encode()]
    if original_id != ORIGINAL_ID:
        return candidates[-3], None
    for data in candidates:
        if sha_bytes(data) == RECORDED_RUBRIC_SHA256:
            return data, True
    return candidates[-3], False  # indent=2, ensure_ascii=False, trailing newline


def build(scorer_dir, rubric, exports, output, original_id=ORIGINAL_ID):
    scorer = Path(scorer_dir) / "compute_coverage.py"
    if sha_bytes(scorer.read_bytes()) != SCORER_SHA256:
        raise ValueError("Scorer differs from the pinned DR Tulu compute_coverage.py")
    data, matches = rubric_file(json.loads(Path(rubric).read_text(encoding="utf-8")), original_id)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    vendor = output / VENDOR
    (vendor / "data").mkdir(parents=True)
    shutil.copy(scorer, vendor / "compute_coverage.py")
    (vendor / "data/valid.json").write_bytes(data)
    status = {"scorer_sha256": {"compute_coverage.py": SCORER_SHA256}, "original_id": original_id,
              "rubric_sha256": sha_bytes(data), "rubric_matches_recorded_runs": matches,
              "arm_order": [], "arms": {}}
    for arm, folder in exports:
        if arm in status["arms"] or not arm.replace("_", "").isalnum():
            raise ValueError(f"Bad or repeated arm name: {arm}")
        lines = (Path(folder) / "outputs.jsonl").read_text().splitlines()
        if len(lines) != 1 or json.loads(lines[0])["original_data"]["orig_id"] != original_id:
            raise ValueError(f"{arm}: expected one answer to the approved question")
        (output / arm).mkdir()
        (output / arm / "outputs.jsonl").write_text(lines[0] + "\n")
        answer = json.loads(lines[0])["final_response"]
        status["arm_order"].append(arm)
        status["arms"][arm] = {"answer_sha256": sha_bytes(answer.encode())}
    (output / "quality-status.json").write_text(json.dumps(status, indent=2) + "\n")
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scorer-dir", required=True)
    parser.add_argument("--rubric", required=True, help="full ResearchQA valid.json (pinned revision)")
    parser.add_argument("--export", action="append", required=True, metavar="ARM=DIR")
    parser.add_argument("--output", required=True)
    parser.add_argument("--original-id", default=ORIGINAL_ID, help="ResearchQA row id being judged")
    args = parser.parse_args()
    exports = [tuple(item.split("=", 1)) for item in args.export]
    print(json.dumps(build(args.scorer_dir, args.rubric, exports, args.output, args.original_id), indent=2))


if __name__ == "__main__":
    main()
