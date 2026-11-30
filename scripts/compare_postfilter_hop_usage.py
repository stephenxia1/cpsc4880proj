"""Compare actual usage in saved native and post-filter-hop run directories."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median


def load_runs(directory):
    runs = {}
    for path in sorted(directory.glob("*/outcome.json")):
        run = path.parent
        outcome = json.loads(path.read_text())
        ledger = json.loads((run / "resources.json").read_text())
        profile = json.loads((run / "profile-metrics.json").read_text())
        runs[run.name] = outcome, ledger, profile
    if not runs:
        raise ValueError(f"No finalized runs in {directory}")
    return runs


def compare(native, hop):
    pairs = [q for q in sorted(native.keys() & hop.keys())
             if native[q][0]["status"] == hop[q][0]["status"] == "completed"]
    for q in pairs:
        if native[q][0]["example_id"] != hop[q][0]["example_id"]:
            raise ValueError(f"Mismatched paper for {q}")
    usage = {
        arm: {
            "outcomes": dict(Counter(o["status"] for o, _, _ in runs.values())),
            "all_finalized_attempts": {k: sum(r[1][k] for r in runs.values())
                                       for k in ("reported_tokens", "charged_tokens", "retrieval_calls")},
        }
        for arm, runs in (("native", native), ("postfilter_hop", hop))
    }
    paired = {}
    for field in ("reported_tokens", "charged_tokens", "retrieval_calls"):
        a = [native[q][1][field] for q in pairs]
        b = [hop[q][1][field] for q in pairs]
        delta = [y - x for x, y in zip(a, b)]
        paired[field] = dict(native_mean=mean(a), hop_mean=mean(b), mean_delta=mean(delta),
                             median_delta=median(delta)) if pairs else None
    stages = {}
    for q in pairs:
        for row in hop[q][2]["filter_rank_substages"]:
            stages.setdefault(row["stage"], []).append(row)
    return dict(usage=usage, paired_cases=pairs, paired_usage=paired,
                hop_substages={stage: {
                    "cases": len(rows),
                    **{k: sum(r[k] for r in rows)
                       for k in ("reported_tokens", "charged_tokens", "retrieval_calls")},
                } for stage, rows in stages.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_runs", type=Path)
    parser.add_argument("hop_runs", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(load_runs(args.native_runs), load_runs(args.hop_runs)), indent=2))
