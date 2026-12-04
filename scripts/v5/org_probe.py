"""Why does rescoring "Ours" (facet_mot_v4) give organization 0.509 under Selene when the suite's
own judge gave 0.868, while the other five metrics match exactly?

Read-only. Prints, for every DeepScholar-Bench suite in Table 1:
  1. each judge job's vLLM version and non-default server arguments (from the suite's own logs);
  2. per-row organization values in the original summary (how many rows are 0, 0.5, 1).
Then compares the original v4 Selene score folder with this account's rescore folder file by file
(same relative path: identical or not), and prints the start of a diff for the first few text
files that differ, so we can see whether the organization judge saw different text.
Anything that looks like an API key is redacted before printing.
"""
import difflib
import hashlib
import json
import os
import re
import sys
from pathlib import Path

TM_S = Path("/nfs/roberts/scratch/cpsc4880/cpsc4880_hyx2")
V5R = Path(os.environ.get("V5R", f"/nfs/roberts/scratch/cpsc4880/{os.environ.get('USER', '')}/v5-rescore"))
SUITES = {  # Table 1 row: (suite folder, llama judge job, mistral judge job)
    "DeepScholar-base": ("qwen35-baselines-1m-v8-dsbench", "34723212", "34723213"),
    "Simple RAG": ("qwen35-simple-v1", "35187911", "35187912"),
    "per-seed, w/o grouping (v1)": ("qwen35-facet-mot-v1", "35106600", "35106601"),
    "per-seed search (v2)": ("qwen35-facet-mot-v2", "35178299", "35178300"),
    "per-paper notes (v3)": ("qwen35-facet-mot-v3", "35197763", "35197764"),
    "Ours (v4)": ("qwen35-facet-mot-v4", "35210242", "35210243"),
    "summary retained (v5)": ("qwen35-facet-mot-v5", "35444650", "35444651"),
}
KEY_RE = re.compile(r"(api[_-]?key[=:\"' ]+)[A-Za-z0-9_\-]{8,}", re.I)


def say(*a):
    print(*a, flush=True)


def red(s):
    return KEY_RE.sub(r"\1<redacted>", s)


def vllm_info(log):
    ver, args, tmpl = None, None, []
    try:
        with open(log, errors="replace") as fh:
            for i, line in enumerate(fh):
                if ver is None and "version" in line and "utils.py" in line:
                    ver = line.strip().split("version")[-1].strip()
                if args is None and "non-default args" in line:
                    a = line.split("non-default args:", 1)[1].strip()
                    a = re.sub(r"'(model_tag|model)': '[^']*'", r"'\1': <snapshot>", a)
                    args = re.sub(r"'port': \d+, ", "", a)
                if re.search(r"chat.template|tokenizer_mode", line, re.I) and len(tmpl) < 3 and "non-default" not in line \
                        and "Initializing" not in line:
                    tmpl.append(line.strip()[:220])
                if i > 400:
                    break
    except OSError as e:
        return f"unreadable ({e.__class__.__name__})", None, []
    return ver, args, tmpl


say("===== 1. judge servers per suite =====")
for row, (suite, jl, jm) in SUITES.items():
    logs = TM_S / suite / "code" / "logs"
    say(f"\n{row}: {suite}")
    for tag, jid in (("llama", jl), ("mistral", jm)):
        cands = sorted(logs.glob(f"*judge*dsbench*{tag}-vllm-{jid}.log")) if os.access(logs, os.R_OK) else []
        if not cands:
            cands = sorted(TM_S.glob(f"{suite}/**/logs/*vllm*{jid}.log"))
        if not cands:
            say(f"  {tag} {jid}: no vLLM log found under {logs}")
            continue
        for c in cands:
            st = c.stat()
            ver, args, tmpl = vllm_info(c)
            say(f"  {tag} {jid}: {c.name} mtime {__import__('time').strftime('%m-%d %H:%M', __import__('time').localtime(st.st_mtime))}")
            say(f"    version {ver}")
            say(f"    args {red(str(args))[:600]}")
            for t in tmpl:
                say(f"    {red(t)}")

say("\n===== 2. organization values in the original summaries =====")
for row, (suite, _, _) in SUITES.items():
    for tag in ("llama", "mistral"):
        f = TM_S / suite / "dsbench_63" / f"score-{tag}" / "summary.json"
        try:
            d = json.loads(f.read_text())
        except Exception as e:  # noqa: BLE001
            say(f"  {row} {tag}: unreadable ({e.__class__.__name__})")
            continue
        for arm, a in d["arms"].items():
            v = [x["organization"]["value"] for x in a.get("per_question", {}).values()
                 if isinstance(x.get("organization"), dict) and x["organization"].get("status") == "completed"]
            if v:
                say(f"  {row} {tag} {arm}: n={len(v)} mean={sum(v)/len(v):.3f} "
                    f"0:{v.count(0)} 0.5:{v.count(0.5)} 1:{v.count(1)} {f.stat().st_mtime:.0f}")

say("\n===== 3. original v4 Selene score folder vs this account's rescore =====")
orig = TM_S / "qwen35-facet-mot-v4" / "dsbench_63" / "score-llama"
new = V5R / "scores" / "score-llama"


def tree(root, depth=3, limit=60):
    out = []
    for dirpath, dirs, files in os.walk(root):
        rel = Path(dirpath).relative_to(root)
        if len(rel.parts) >= depth:
            dirs[:] = []
        dirs.sort()
        out.append(f"  {rel}/ ({len(files)} files) {sorted(files)[:6]}")
        if len(out) >= limit:
            out.append("  ...")
            break
    return out


for name, root in (("original", orig), ("rescore", new)):
    say(f"\n{name}: {root}")
    if not os.access(root, os.R_OK):
        say("  unreadable")
        continue
    for line in tree(root):
        say(line)


def files(root):
    out = {}
    for dirpath, _, fs in os.walk(root):
        for f in fs:
            p = Path(dirpath) / f
            out[str(p.relative_to(root))] = p
    return out


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


if os.access(orig, os.R_OK) and os.access(new, os.R_OK):
    fo, fn = files(orig), files(new)
    common = sorted(set(fo) & set(fn))
    say(f"\nfiles: original {len(fo)}, rescore {len(fn)}, same relative path {len(common)}")
    say(f"  only in original (first 15): {sorted(set(fo) - set(fn))[:15]}")
    say(f"  only in rescore (first 15): {sorted(set(fn) - set(fo))[:15]}")
    same, diff = [], []
    for r in common:
        try:
            (same if sha(fo[r]) == sha(fn[r]) else diff).append(r)
        except OSError:
            pass
    say(f"  identical {len(same)}, different {len(diff)}")
    say(f"  different (first 40): {diff[:40]}")
    shown = 0
    for r in diff:
        if shown >= 4 or fo[r].stat().st_size > 3_000_000:
            continue
        try:
            a = fo[r].read_text().splitlines()
            b = fn[r].read_text().splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        shown += 1
        say(f"\n--- diff of {r} (original {len(a)} lines, rescore {len(b)} lines)")
        for line in list(difflib.unified_diff(a, b, "original", "rescore", n=1, lineterm=""))[:50]:
            say("  " + red(line)[:300])
    # Organization outputs, if the scorer kept them per row.
    for r in sorted(set(fo) | set(fn)):
        if "organ" in r.lower():
            say(f"  organization file: {r} original={'yes' if r in fo else 'no'} rescore={'yes' if r in fn else 'no'}")
sys.exit(0)
