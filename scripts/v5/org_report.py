"""Summarize the organization rescore (scripts/plans/v5_org_rescore.sh).

For every Table 1 system and judge: the original score and each rescoring session's score on the
papers all seven systems completed; agreement with the original row by row; agreement between
sessions; the decision patterns (1,1 prefers ours both ways, 0,0 prefers the human section both
ways, 1,0 always "A", 0,1 always "B"); and exact sign tests of Ours against DeepScholar-base for
the original, each session, and the per-row mean over sessions.
Also checks that the copied inputs were not changed and records each session's prefix-caching
setting from its vLLM log. Writes org-report.json next to its printed report.
"""
import csv
import hashlib
import json
import os
import re
import sys
from math import comb
from pathlib import Path

ROOT = Path(os.environ["ORG_ROOT"])
OUT = Path(os.environ["ORG_OUT"])
LOGS = Path(os.environ.get("ORG_LOGS", "logs"))
SYSTEMS = {"base": "deepscholar", "simple": "simple", "v1": "facet_mot", "v2": "facet_mot_v2",
           "v3": "facet_mot_v3", "v4": "facet_mot_v4", "v5": "facet_mot_v5"}
LABEL = {"base": "DeepScholar-base", "simple": "Simple RAG", "v1": "per-seed, w/o grouping",
         "v2": "per-seed search", "v3": "per-paper notes", "v4": "Ours", "v5": "summary retained"}
PUBLISHED_55 = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24, 25,
                26, 27, 29, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 43, 44, 45, 46, 47, 48, 49, 50, 51,
                52, 53, 54, 55, 56, 59, 60, 61, 62]


def say(*a):
    print(*a, flush=True)


def sign_test(pairs):
    w = sum(a > b for a, b in pairs)
    l_ = sum(a < b for a, b in pairs)
    n = w + l_
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(w, l_) + 1)) / 2 ** n)
    return w, l_, len(pairs) - n, p


orig = json.loads((OUT / "orig-decisions.json").read_text())
inputs = json.loads((OUT / "inputs.json").read_text())
report = {"sessions": {}, "systems": {}, "checks": {}}

# input integrity
changed = []
for key, arm in SYSTEMS.items():
    for tag in ("llama", "mistral"):
        for fid, digest in inputs[key][tag]["rows"].items():
            f = ROOT / f"inputs-{tag}" / "deepscholar_input" / arm / fid / "intro.md"
            if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
                changed.append(f"{tag}/{arm}/{fid}")
report["checks"]["inputs_changed"] = changed
say(f"inputs unchanged after scoring: {not changed} {changed[:5]}")

rows_by_sys = {k: set(inputs[k]["llama"]["rows"]) & set(inputs[k]["mistral"]["rows"]) for k in SYSTEMS}
common = sorted(set.intersection(*rows_by_sys.values()), key=int)
report["common_rows"] = common
say(f"rows every system completed: {len(common)}; same as the published 55: {[int(r) for r in common] == PUBLISHED_55}")


def load_session(tag, sdir):
    s = json.loads((sdir / "summary.json").read_text())
    out = {}
    for key, arm in SYSTEMS.items():
        pq = s.get("arms", {}).get(arm, {}).get("per_question", {})
        rows = {}
        for fid, m in pq.items():
            c = m.get("organization") or {}
            if c.get("status") != "completed":
                continue
            v1 = v2 = None
            f = sdir / arm / "organization" / fid / "deepscholar_base.csv"
            try:
                with open(f, newline="") as fh:
                    r = next(csv.DictReader(fh))
                v1, v2 = int(float(r["organization_v1"])), int(float(r["organization_v2"]))
            except Exception:  # noqa: BLE001
                pass
            rows[fid] = [v1, v2, c["value"]]
        out[key] = rows
    return s.get("status"), out


def caching(session):
    for f in sorted(LOGS.glob(f"org-judge*-vllm-*-{session}.log")):
        m = re.search(r"enable_prefix_caching=(\w+)", f.read_text(errors="replace"))
        if m:
            return m.group(1)
    return "unknown"


sessions = {"llama": {}, "mistral": {}}
for tag in sessions:
    for sdir in sorted((ROOT / "scores" / tag).glob("*")):
        if not sdir.is_dir() or ".partial-" in sdir.name or sdir.name.startswith(".") or not (sdir / "summary.json").exists():
            continue
        status, data = load_session(tag, sdir)
        sessions[tag][sdir.name] = data
        report["sessions"][sdir.name] = {"judge": tag, "status": status, "prefix_caching": caching(sdir.name)}
        say(f"{tag} session {sdir.name}: status {status}, prefix caching {report['sessions'][sdir.name]['prefix_caching']}")


def mean(rows, fids):
    v = [rows[f][2] for f in fids if f in rows and rows[f][2] is not None]
    return (sum(v) / len(v), len(v)) if v else (None, 0)


def patterns(rows, fids):
    p = {"1,1": 0, "0,0": 0, "1,0": 0, "0,1": 0}
    for f in fids:
        if f in rows and rows[f][0] is not None:
            p[f"{rows[f][0]},{rows[f][1]}"] += 1
    return p


for tag in ("llama", "mistral"):
    say(f"\n===== {tag}: organization on the {len(common)} common papers =====")
    names = sorted(sessions[tag])
    say("system                   original  " + "  ".join(f"{n:>9s}" for n in names) + "   mean   min-max")
    for key in SYSTEMS:
        o = orig[tag][key]
        om, _ = mean(o, common)
        sm = [mean(sessions[tag][n].get(key, {}), common)[0] for n in names]
        valid = [x for x in sm if x is not None]
        avg = sum(valid) / len(valid) if valid else None
        cells = "  ".join(f"{x:9.3f}" if x is not None else "        -" for x in sm)
        rng = f"{min(valid):.3f}-{max(valid):.3f}" if valid else "-"
        say(f"{LABEL[key]:24s} {om:8.3f}  {cells}  {avg if avg is None else round(avg, 3)!s:>6s}  {rng}")
        rec = report["systems"].setdefault(key, {}).setdefault(tag, {})
        rec.update(original=om, sessions=dict(zip(names, sm)), mean=avg)
        rec["patterns"] = {"original": patterns(o, common), **{n: patterns(sessions[tag][n].get(key, {}), common) for n in names}}
        rec["agree_with_original"] = {n: sum(1 for f in common if f in sessions[tag][n].get(key, {}) and f in o
                                             and sessions[tag][n][key][f][2] == o[f][2]) for n in names}
        agree = {}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                ra, rb = sessions[tag][a].get(key, {}), sessions[tag][b].get(key, {})
                agree[f"{a}~{b}"] = sum(1 for f in common if f in ra and f in rb and ra[f][:2] == rb[f][:2])
        rec["agree_between_sessions"] = agree
    say("\nrows with the same score as the original (of %d):" % len(common))
    for key in SYSTEMS:
        r = report["systems"][key][tag]["agree_with_original"]
        say(f"  {LABEL[key]:24s} " + "  ".join(f"{n} {v:2d}" for n, v in r.items()))
    say("\nrows with identical decisions in two sessions:")
    for key in SYSTEMS:
        r = report["systems"][key][tag]["agree_between_sessions"]
        say(f"  {LABEL[key]:24s} " + "  ".join(f"{n} {v:2d}" for n, v in r.items()))
    say("\ndecision patterns 1,1 / 0,0 / 1,0 (always A) / 0,1 (always B):")
    for key in SYSTEMS:
        r = report["systems"][key][tag]["patterns"]
        say(f"  {LABEL[key]:24s} " + "  ".join(f"{n} {p['1,1']}/{p['0,0']}/{p['1,0']}/{p['0,1']}" for n, p in r.items()))
    say("\nOurs vs DeepScholar-base, exact sign test on the common papers:")
    tests = {}
    for n, src in [("original", orig[tag])] + [(n, sessions[tag][n]) for n in names]:
        a, b = src.get("v4", {}), src.get("base", {})
        pairs = [(a[f][2], b[f][2]) for f in common if f in a and f in b and a[f][2] is not None and b[f][2] is not None]
        tests[n] = sign_test(pairs)
    if names:
        pm = []
        for f in common:
            va = [sessions[tag][n]["v4"][f][2] for n in names if f in sessions[tag][n].get("v4", {})]
            vb = [sessions[tag][n]["base"][f][2] for n in names if f in sessions[tag][n].get("base", {})]
            if va and vb:
                pm.append((sum(va) / len(va), sum(vb) / len(vb)))
        tests["per-row mean over sessions"] = sign_test(pm)
    for n, (w, l_, t, p) in tests.items():
        say(f"  {n:28s} {w}W/{l_}L/{t}T p={p:.3g}")
    report.setdefault("sign_tests", {})[tag] = {n: dict(zip(("wins", "losses", "ties", "p"), v)) for n, v in tests.items()}

(OUT / "org-report.json").write_text(json.dumps(report, indent=1) + "\n")
say(f"\nwrote {OUT / 'org-report.json'}")
sys.exit(0)
