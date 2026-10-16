"""DeepScholar-Bench, June-2025 snapshot: write the related-work section for 63 arXiv papers.

Protocol follows the paper: search is limited to arXiv, with nothing published on or after
the query paper's date. Scoring runs the official eval (repo commit pinned in
scripts/setup/fetch_third_party.sh) in its own environment, with GPT-4.1 for nuggets and
GPT-4o for every other metric, as in paper v2.
"""

import csv
import glob
import json
import math
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from ..citations import render
from ..env import DEEPSCHOLAR_DIR, cache_dir
from ..policy import ToolPolicy, arxiv_id
from .base import Benchmark, Item, read_outputs, run_checked, source_lookup

# The official task text (deepscholar_base/main.py) without its numbered-reference format
# instructions. Our systems cite with <cite id="..."> tags, and export() turns those into
# the [n](https://arxiv.org/abs/ID) links the deepscholar_base parser reads; asking for a
# hand-written reference list as well would conflict with that.
TASK = (
    "Your task is to write a Related Works section for an academic paper given the paper's "
    "abstract. Only include references from arXiv that are published before {cutoff_date}, and "
    "cite a source for every claim that refers to one. Do not exceed 600 words for the related "
    "works section. Here is the paper abstract: {abstract}"
)

JUDGE = "gpt-4o-2024-08-06"
NUGGET_JUDGE = "gpt-4.1-2025-04-14"
METRICS = (
    "organization", "nugget_coverage", "reference_coverage", "document_importance",
    "cite_p", "claim_coverage", "coverage_relevance_rate",
)
LLM_METRICS = {"organization", "nugget_coverage", "cite_p", "claim_coverage", "coverage_relevance_rate"}
_DATE_LINE = re.compile(r"^\d{4}-\d{2}-\d{2} · [^\n]*\n")  # ArxivSearchTool's first snippet line


def _dataset() -> pd.DataFrame:
    return pd.read_csv(DEEPSCHOLAR_DIR / "dataset" / "papers_with_related_works.csv")


def fixed_nugget_dir(dest: Path) -> Path:
    """Ground-truth nuggets in a folder per dataset row, matched by qid.

    In the released gt_nuggets_outputs/, 20 of the 63 numbered folders (17, 23-26, 29-31,
    39-41, 47-49, 53-56, 58, 62) hold another paper's nuggets; the right files sit in nested
    folders. The scorer reads <dir>/<row>/res.json, so we rebuild the folder by qid.
    """
    if (dest / "62" / "res.json").exists():
        return dest
    by_qid = {}
    for path in glob.glob(str(DEEPSCHOLAR_DIR / "dataset" / "gt_nuggets_outputs" / "**" / "res.json"), recursive=True):
        with open(path, encoding="utf-8") as f:
            by_qid.setdefault(json.load(f)["qid"], path)
    for row, aid in enumerate(_dataset()["arxiv_id"]):
        (dest / str(row)).mkdir(parents=True, exist_ok=True)
        shutil.copy(by_qid[aid], dest / str(row) / "res.json")
    return dest


class DeepScholar(Benchmark):
    name = "deepscholar"
    tool_mode = "arxiv"

    def load(self) -> List[Item]:
        items = []
        for row_index, row in _dataset().iterrows():
            cutoff = str(row["published_date"])
            items.append(
                Item(
                    id=str(row["arxiv_id"]),
                    problem=TASK.format(cutoff_date=cutoff, abstract=row["abstract"]),
                    # DR Tulu's long-form (scientific report) instructions.
                    dataset_name="sqav2",
                    policy=ToolPolicy.build(
                        blocked_urls=[row["abs_url"], row["arxiv_link"]],
                        allowed_hosts=["arxiv.org"],
                        date_cutoff=cutoff[:10],
                    ),
                    original={"row_index": int(row_index), "arxiv_id": row["arxiv_id"], "title": row["title"], "published_date": cutoff},
                )
            )
        return items

    def export(self, run_dir: Path) -> Dict[str, Any]:
        """Write deepscholar/input/<row>/{intro.md,paper.csv} in the deepscholar_base format."""
        root = run_dir / "deepscholar" / "input"
        if root.exists():
            shutil.rmtree(root)
        stats = {"papers": 0, "with_citations": 0, "cites": 0, "unknown_ids": 0, "non_arxiv_ids": 0}
        for row in read_outputs(run_dir):
            lookup = source_lookup(row)

            def arxiv_only(sid: str):
                source = lookup(sid)
                if source and not arxiv_id(source.get("url", "")):
                    stats["non_arxiv_ids"] += 1
                    return None
                return source

            body, refs, counts = render(
                row["final_response"],
                arxiv_only,
                marker=lambda n, s: f"[{n}](https://arxiv.org/abs/{arxiv_id(s['url'])})",
                key=lambda s: arxiv_id(s["url"]),
            )
            folder = root / str(row["original_data"]["row_index"])
            folder.mkdir(parents=True)
            (folder / "intro.md").write_text(body + "\n", encoding="utf-8")
            with open(folder / "paper.csv", "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["id", "title", "snippet"])
                writer.writeheader()
                for ref in refs:
                    writer.writerow({"id": arxiv_id(ref["url"]), "title": ref["title"], "snippet": _DATE_LINE.sub("", ref["text"])})
            stats["papers"] += 1
            stats["with_citations"] += bool(refs)
            stats["cites"] += counts["cites"]
            stats["unknown_ids"] += counts["unknown_ids"]
        return stats

    def score(self, run_dir: Path, retry_failed: bool = False) -> Dict[str, Any]:
        stats = self.export(run_dir)
        scores_dir = run_dir / "scores"
        nuggets = fixed_nugget_dir(run_dir.parent / "_deepscholar_nuggets_fixed")
        python = os.environ.get("MOT_DEEPSCHOLAR_PYTHON", "python")
        common = [
            "--modes", "deepscholar_base",
            "--input-folder", (run_dir / "deepscholar" / "input").resolve(),
            "--dataset-path", "dataset/papers_with_related_works.csv",
            "--important-citations-path", "dataset/important_citations.csv",
            "--nugget-groundtruth-dir-path", nuggets.resolve(),
        ]
        out_main = (scores_dir / "deepscholar" / "gpt4o").resolve()
        out_nug = (scores_dir / "deepscholar" / "gpt41").resolve()
        log = scores_dir / "deepscholar.log"
        # MOT_DEEPSCHOLAR_METRICS limits which metrics run, e.g. the two that need no LLM judge
        # ("reference_coverage,document_importance") while there are no OpenAI credits.
        wanted = [m for m in os.environ.get("MOT_DEEPSCHOLAR_METRICS", ",".join(METRICS)).split(",") if m]
        unknown = set(wanted) - set(METRICS)
        if unknown:
            raise ValueError(f"Unknown DeepScholar metrics: {sorted(unknown)}")
        others = [m for m in wanted if m != "nugget_coverage"]
        scores_dir.mkdir(exist_ok=True)
        failures = scores_dir / "openalex_failures.jsonl"
        failures.unlink(missing_ok=True)
        if others:
            run_checked([python, "-m", "eval.main", *common, "--evals", *others, "--output-folder", out_main, "--model-name", JUDGE], DEEPSCHOLAR_DIR, log, env=scorer_env(failures))
        if "nugget_coverage" in wanted:
            run_checked([python, "-m", "eval.main", *common, "--evals", "nugget_coverage", "--output-folder", out_nug, "--model-name", NUGGET_JUDGE], DEEPSCHOLAR_DIR, log)

        means = {}
        for metric in wanted:
            folder = out_nug if metric == "nugget_coverage" else out_main
            means[metric] = _metric_mean(folder / metric / "deepscholar_base.csv", metric, n_papers=63)
        # document_importance counts a failed citation-count lookup as missing and carries on,
        # which lowers the score without a trace; report no score rather than a wrong one.
        lookup_failures = sum(1 for _ in open(failures, encoding="utf-8")) if failures.exists() else 0
        if lookup_failures and "document_importance" in means:
            means["document_importance"] = None
        # A run scored for some metrics keeps the others from its previous summary (named in
        # carried_over), so scoring one metric later does not erase the rest.
        previous = scores_dir / "summary.json"
        prior = json.loads(previous.read_text(encoding="utf-8")) if previous.exists() else {}
        carried = [m for m in METRICS if m not in wanted and prior.get(m) is not None]
        means.update({m: prior[m] for m in carried})
        present = [v for v in means.values() if v is not None]
        geo = math.exp(sum(math.log(max(v, 1e-9)) for v in present) / len(present)) if len(present) == len(METRICS) else None
        return {**means, "carried_over": carried, "geometric_mean": geo, "openalex_lookup_failures": lookup_failures, **{f"export_{k}": v for k, v in stats.items()}, "judges": sorted({NUGGET_JUDGE if m == "nugget_coverage" else JUDGE for m in wanted if m in LLM_METRICS})}


def scorer_env(failures: Path) -> Dict[str, str]:
    """The scorer's environment with mot/scorer_shims on PYTHONPATH (see its sitecustomize)."""
    shims = str(Path(__file__).resolve().parent.parent / "scorer_shims")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (shims, env.get("PYTHONPATH")) if p)
    env["MOT_OA_SCORER_CACHE"] = str(cache_dir() / "openalex_scorer.sqlite")
    env["MOT_OA_SCORER_FAILURES"] = str(failures.resolve())
    return env


def _metric_mean(path: Path, metric: str, n_papers: int):
    """Mean over all papers, counting a paper the scorer skipped as 0.

    The scorer drops papers whose text has no arXiv link instead of scoring them 0.
    """
    if not path.exists():
        return None
    df = pd.read_csv(path)
    column = metric if metric in df.columns else df.select_dtypes("number").columns[-1]
    values = pd.to_numeric(df[column], errors="coerce").fillna(0).tolist()
    # The scorer stores mean graded relevance on its 0/1/2 scale; the paper reports
    # RR = sum(rel) / (2|S|), so halve it.
    scale = 0.5 if metric == "coverage_relevance_rate" else 1.0
    return scale * sum(values) / n_papers
