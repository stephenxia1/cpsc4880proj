"""Native narrative exports; no generation-time access to rubric datasets."""

import csv
import json
import re
from pathlib import Path

from mot.policy import arxiv_id
from .budget import GuardError
from .integration import Request, _write_json


def export(run: Path, destination: Path):
    outcome = json.loads((run / "outcome.json").read_text())
    if outcome["status"] != "completed":
        raise GuardError("Cannot export a failed generation as a scored report")
    request = Request.from_dict(json.loads((run / "request.json").read_text()))
    narrative = (run / "intro.md").read_text()
    sources = json.loads((run / "sources.json").read_text())
    destination.mkdir(parents=True, exist_ok=False)
    if request.benchmark == "deepscholar":
        folder = destination / "deepscholar" / "input" / str(request.row_index)
        folder.mkdir(parents=True)
        records = []
        for source in sources:
            aid = arxiv_id(source["url"])
            if not aid:
                raise GuardError("Non-arXiv source in DeepScholar export")
            # The official parser matches IDs from Markdown URLs literally,
            # including an optional version suffix. Preserve that exact ID.
            match = re.search(r"arxiv\.org/abs/([^)\s?#]+)", source["url"])
            if not match:
                raise GuardError("Expected a native arXiv abstract link")
            records.append(dict(id=match.group(1), title=source["title"], snippet=source["snippet"]))
        with (folder / "paper.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["id", "title", "snippet"])
            writer.writeheader()
            writer.writerows(records)
        (folder / "intro.md").write_text(narrative)
    elif request.benchmark == "drb2":
        if type(request.task_index) is not int:
            raise GuardError("Missing DRB II task index")
        folder = destination / "drb2" / "report" / "deepscholar_base"
        folder.mkdir(parents=True)
        (folder / f"idx-{request.task_index}.md").write_text(narrative)
    else:
        if not request.original_id:
            raise GuardError("Missing ResearchQA original ID")
        # Existing project ResearchQA scoring reads only these IDs and answer
        # fields. No DR-Tulu citation renderer is applied to native Markdown.
        row = dict(example_id=request.example_id, final_response=narrative,
                   original_data={"orig_id": request.original_id},
                   sources={str(i): s for i, s in enumerate(sources)})
        (destination / "outputs.jsonl").write_text(json.dumps(row) + "\n")
    _write_json(destination / "export.json", {
        "benchmark": request.benchmark, "example_id": request.example_id,
        "answer_artifact": "intro.md", "scoring_invoked": False,
        "global_budget_enforced": outcome.get("global_budget_enforced", False),
        "retrieval_policy_enforced": outcome.get("retrieval_policy_enforced", False),
    })
    return destination
