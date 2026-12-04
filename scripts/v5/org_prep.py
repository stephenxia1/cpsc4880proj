"""Prepare the organization rescore: copy, for every Table 1 system and both judges, the exact
judge inputs the original suite judge saw (deepscholar_input/<arm>/<row>/), and extract the
original per-row organization decisions.

The organization judge is asked twice which related-work section is better organized, with the
generated section first (organization_v1 = 1 if it picks the generated one) and then second
(organization_v2 = 1 if it picks the generated one); the row's score is their mean. The original
score folders keep these two decisions per row, so we can tell a consistent preference (1,1 or
0,0) from a position-driven tie (1,0: always "A"; 0,1: always "B").

Writes:
  $ORG_ROOT/inputs-<judge>/deepscholar_input/<arm>/<row>/   copies (org_report.py rechecks digests)
  $ORG_OUT/orig-decisions.json   {judge: {system: {row: [v1, v2, value]}}}
  $ORG_OUT/inputs.json           per system and judge: source folder, rows copied, digests,
                                 and whether the two judges saw identical inputs
Read-only on the teammate's folders.
"""
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

TM_S = Path("/nfs/roberts/scratch/cpsc4880/cpsc4880_hyx2")
ROOT = Path(os.environ["ORG_ROOT"])
OUT = Path(os.environ["ORG_OUT"])
SYSTEMS = {  # Table 1 key: (suite folder, arm)
    "base": ("qwen35-baselines-1m-v8-dsbench", "deepscholar"),
    "simple": ("qwen35-simple-v1", "simple"),
    "v1": ("qwen35-facet-mot-v1", "facet_mot"),
    "v2": ("qwen35-facet-mot-v2", "facet_mot_v2"),
    "v3": ("qwen35-facet-mot-v3", "facet_mot_v3"),
    "v4": ("qwen35-facet-mot-v4", "facet_mot_v4"),
    "v5": ("qwen35-facet-mot-v5", "facet_mot_v5"),
}
JUDGES = ("llama", "mistral")
problems = []


def say(*a):
    print(*a, flush=True)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def find_inputs(suite, tag, arm):
    for cand in (TM_S / suite / "dsbench_63" / f"score-{tag}" / "deepscholar_input" / arm,
                 TM_S / suite / "dsbench_63" / "deepscholar_input" / arm):
        if cand.is_dir() and os.access(cand, os.R_OK):
            return cand
    return None


inputs, decisions = {}, {}
for tag in JUDGES:
    decisions[tag] = {}
    for key, (suite, arm) in SYSTEMS.items():
        src = find_inputs(suite, tag, arm)
        rec = {"suite": suite, "arm": arm, "source": str(src) if src else None, "rows": {}}
        inputs.setdefault(key, {})[tag] = rec
        if src is None:
            problems.append(f"{tag} {key}: no deepscholar_input/{arm} found")
            continue
        dst_arm = ROOT / f"inputs-{tag}" / "deepscholar_input" / arm
        for row_dir in sorted(src.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 999):
            if not (row_dir / "intro.md").exists():
                continue
            dst = dst_arm / row_dir.name
            if dst.exists():
                same = all((dst / f.name).exists() and sha(dst / f.name) == sha(f) for f in row_dir.iterdir() if f.is_file())
                if not same:
                    problems.append(f"{tag} {key} row {row_dir.name}: existing copy differs from source")
            else:
                dst.mkdir(parents=True)
                for f in row_dir.iterdir():
                    if f.is_file():
                        shutil.copy2(f, dst / f.name)
            rec["rows"][row_dir.name] = sha(row_dir / "intro.md")
        # original per-row decisions
        orig = TM_S / suite / "dsbench_63" / f"score-{tag}"
        try:
            summ = json.loads((orig / "summary.json").read_text())["arms"][arm]["per_question"]
        except Exception as e:  # noqa: BLE001
            summ = {}
            problems.append(f"{tag} {key}: original summary unreadable ({e.__class__.__name__})")
        dec = {}
        for fid in rec["rows"]:
            f = orig / arm / "organization" / fid / "deepscholar_base.csv"
            val = (summ.get(fid, {}).get("organization") or {}).get("value")
            try:
                with open(f, newline="") as fh:
                    r = next(csv.DictReader(fh))
                v1, v2 = int(float(r["organization_v1"])), int(float(r["organization_v2"]))
                if val is not None and abs((v1 + v2) / 2 - val) > 1e-9:
                    problems.append(f"{tag} {key} row {fid}: csv decisions {v1},{v2} disagree with summary {val}")
                dec[fid] = [v1, v2, val]
            except Exception as e:  # noqa: BLE001
                dec[fid] = [None, None, val]
                problems.append(f"{tag} {key} row {fid}: no decision csv ({e.__class__.__name__})")
        decisions[tag][key] = dec
        say(f"{tag} {key:6s} {arm:13s} rows {len(rec['rows']):2d} from {src}")

say("\ninputs identical between the two judges' original exports:")
for key in SYSTEMS:
    a, b = inputs[key].get("llama", {}).get("rows", {}), inputs[key].get("mistral", {}).get("rows", {})
    common = set(a) & set(b)
    diff = sorted((r for r in common if a[r] != b[r]), key=int)
    inputs[key]["identical_rows"] = len(common) - len(diff)
    inputs[key]["differing_rows"] = diff
    say(f"  {key:6s} rows in both {len(common)}, identical {len(common) - len(diff)}, differ {diff[:10]}")

say("\noriginal decision patterns (v1,v2): 1,1 prefers ours both ways; 0,0 prefers human both ways;"
    " 1,0 always picks A; 0,1 always picks B")
for tag in JUDGES:
    for key in SYSTEMS:
        pats = {}
        for v1, v2, _ in decisions[tag].get(key, {}).values():
            if v1 is not None:
                pats[f"{v1},{v2}"] = pats.get(f"{v1},{v2}", 0) + 1
        say(f"  {tag:7s} {key:6s} {dict(sorted(pats.items()))}")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "orig-decisions.json").write_text(json.dumps(decisions, indent=1) + "\n")
(OUT / "inputs.json").write_text(json.dumps(inputs, indent=1) + "\n")
if problems:
    say(f"\n{len(problems)} problems:")
    for p in problems[:40]:
        say("  " + p)
sys.exit(1 if any("no deepscholar_input" in p or "existing copy differs" in p for p in problems) else 0)
