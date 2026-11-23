"""Run-status grid for the pre-registered multi-question study (report section 11).

Reads results/retained-matched-300k-hopq-<slug>-v1/REFERENCE.json where it exists; otherwise the
request's plan log (a question with no completed run writes no REFERENCE.json)."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = [  # slug, request folder of the run that counts
    ("sentiment-control", "024b-hopq-sentiment-control-rerun"),
    ("av-datasets", "025-hopq-av-datasets"),
    ("speech-coding", "026b-hopq-speech-coding-rerun"),
    ("word2vec", "027-hopq-word2vec"),
    ("radar-dnn", "028-hopq-radar-dnn"),
    ("cantonese-asr", "029-hopq-cantonese-asr"),
    ("spp-cnn", "030-hopq-spp-cnn"),
    ("lowres-face", "031-hopq-lowres-face"),
]
ARMS = ["mot", "mot_hop_d1", "mot_hop_chain_d2", "mot_search1"]


def cause(error):
    if error is None:
        return None
    if "No sources passed relevance filtering" in error:
        return "relevance filter"
    if "Invalid specialist task" in error:
        return "invalid planner task"
    if "Invalid JSON: EOF while parsing" in error:
        return ("planner output truncated" if "for Plan" in error
                else "hop router output truncated" if "for HopChoice" in error else "output truncated")
    return error.split("\n")[0][:80]


def from_reference(path):
    ref = json.loads(path.read_text())
    out = {}
    for row in ref["runs"]:
        arm = row.get("replicate_of", row["arm"])
        out.setdefault(arm, []).append((row["status"], cause(row.get("error"))))
    return ref.get("original_id"), out


def from_plan_log(path):
    out, last = {}, None
    for line in path.read_text().splitlines():
        m = re.search(r"(\S+)_r(\d) attempt \d+ did not complete", line)
        if m:
            last = m.group(1)
            continue
        if last and line.strip().startswith("error:"):
            out.setdefault(last, []).append(("failed", cause(line.split("error:", 1)[1].strip())))
            last = None
    return None, out


def matrix():
    rows = []
    for slug, request in QUESTIONS:
        ref = ROOT / f"results/retained-matched-300k-hopq-{slug}-v1/REFERENCE.json"
        log = ROOT / f"cluster/runs/{request}/plan.log"
        if ref.exists():
            oid, runs = from_reference(ref)
        elif log.exists():
            oid, runs = from_plan_log(log)
        else:
            rows.append({"question": slug, "pending": True})
            continue
        cells = {}
        for arm in ARMS:
            got = runs.get(arm, [])
            cells[arm] = {"completed": sum(s == "completed" for s, _ in got), "runs": len(got),
                          "causes": sorted({c for s, c in got if s == "failed" and c})}
        rows.append({"question": slug, "original_id": oid, "cells": cells})
    return rows


if __name__ == "__main__":
    rows = matrix()
    if "--json" in sys.argv:
        print(json.dumps(rows, indent=1))
    else:
        print("| Question | " + " | ".join(ARMS) + " |")
        print("|---|" + "---|" * len(ARMS))
        for r in rows:
            if r.get("pending"):
                print(f"| {r['question']} | pending |")
                continue
            cells = []
            for arm in ARMS:
                c = r["cells"][arm]
                cells.append(f"{c['completed']}/2" + (f" ({', '.join(c['causes'])})" if c["causes"] else ""))
            print(f"| {r['question']} | " + " | ".join(cells) + " |")
