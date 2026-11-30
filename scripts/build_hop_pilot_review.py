"""Prepare the pilot's blinded review packet; keep policy labels separate."""
import hashlib
import json
from pathlib import Path
import sys

from mot.policy import normalize_url
from scripts.baseline_outcomes import provider_interruption


def read(path):
    return json.loads(path.read_text())


def main(suite):
    release = read(suite / "release.json")
    phase, = release["phases"]
    root = suite / phase["name"] / "runs"
    policies = phase["pilot_policies"]
    review, key, outcomes = {}, {}, {}
    for i in phase["retry_rows"]:
        q = f"q{i:02d}"
        runs = {policy: root / policy / q for policy in policies}
        outcomes[q] = {}
        for policy, run in runs.items():
            if not (run / "outcome.json").is_file():
                outcomes[q][policy] = {"status": "missing"}
                continue
            o = read(run / "outcome.json")
            o["provider_interruption"] = provider_interruption(run, o)
            resources = read(run / "resources.json")
            o.update({k: resources[k] for k in ("reported_tokens", "acquisition_queries", "retrieval_calls")})
            outcomes[q][policy] = o
        if any(o["status"] != "completed" for o in outcomes[q].values()):
            continue
        pools, new, kept = {}, {}, {}
        for policy, run in runs.items():
            pools[policy] = {normalize_url(r["url"]): r
                             for r in read(run / "comparison-source-pool.RESTRICTED.json")}
            kept[policy] = {normalize_url(r["url"]) for r in read(run / "sources.json")}
            actions = read(run / "profile-metrics.json")["comparison_audit"]
            new[policy] = {normalize_url(url) for action in actions if action.get("slot") == 2
                           and action.get("round") == 2 for url in action.get("added_urls", [])}
        shared = [set(pools[p]) - new[p] for p in policies]
        if shared[0] != shared[1]:
            raise ValueError(f"Shared acquisition pool differs for {q}")
        all_candidates = set.union(*new.values())
        combined = {u: row for pool in pools.values() for u, row in pool.items()}
        rows = []
        key[q] = {}
        for url in sorted(all_candidates, key=lambda u: hashlib.sha256(f"{q}:{u}".encode()).hexdigest()):
            label = f"C{len(rows) + 1:02d}"
            rows.append({"id": label, "title": combined[url]["title"], "abstract": combined[url]["snippet"]})
            key[q][label] = {p: {"added": url in new[p], "kept": url in kept[p]} for p in policies}
        review[q] = {"target": read(next(iter(runs.values())) / "request.json")["prompt"],
                     "shared_pool": [{k: combined[u][k] for k in ("title", "snippet")}
                                     for u in sorted(shared[0])],
                     "candidates": rows}
    for name, data in (("pilot-review.RESTRICTED.json", review),
                       ("pilot-review-key.RESTRICTED.json", key), ("pilot-outcomes.json", outcomes)):
        with (suite / name).open("x") as f:
            json.dump(data, f, indent=2)
    print(f"Prepared {len(review)} matched pairs for blinded review; {len(outcomes) - len(review)} unavailable.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
