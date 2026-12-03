"""Separate finalized per-paper failures from shared or unauditable failures."""
import json
import re

from experiments.deepscholar_baseline.shared_arxiv import TRANSIENT_SERVER_ERRORS


def provider_interruption(run, outcome):
    """Finalized provider failures are neither model failures nor zeros."""
    if outcome.get("status") != "failed" or not (run / "resources.json").is_file():
        return False
    fatal = json.loads((run / "resources.json").read_text()).get("fatal")
    return isinstance(fatal, str) and fatal.startswith(("Provider unavailable: arxiv (",
                                                         "Provider unavailable: openalex ("))


def expected_failure(run, outcome):
    if outcome.get("status") != "failed":
        return None
    error = outcome.get("error")
    resources = run / "resources.json"
    audit = run / "retrieval-audit.json"
    if not resources.is_file() or not audit.is_file():
        return None
    ledger = json.loads(resources.read_text())
    events = json.loads(audit.read_text())
    if "fatal" not in ledger or ledger["fatal"] is not None:
        return None
    # Older audits don't flag optional full-text HTTP responses individually.
    # A completed read event confirms the adapter handled missing text/redirects.
    handled_read = any(e.get("operation") == "read_fulltext" for e in events)
    if any(e.get("status") != 200 and not (
        (e.get("provider") == "arxiv" and e.get("status") in TRANSIENT_SERVER_ERRORS | {429}
         and e.get("will_retry") is True and e.get("recovered") is True)
        or (e.get("provider") == "openalex" and e.get("status") in {404, 429})
        or (handled_read and e.get("provider") == "arxiv"
            and e.get("status") in {301, 302, 303, 307, 308, 404})
    ) for e in events if e.get("operation") == "http"):
        return None
    if (ledger.get("budget_handoff") and ledger.get("denial_reason") == "report_budget"
            and "BudgetExhausted" in str(error)):
        return "report_budget"
    searches = [e for e in events if e.get("operation") == "search"]
    # Native LOTUS treats braces in the question as DataFrame column references.
    # Match the missing column to actual task text; don't swallow arbitrary ValueErrors.
    missing_column = re.fullmatch(r"ValueError: Column ([^{}\r\n]*) not found in DataFrame", error or "")
    if (missing_column and ledger.get("stage") == "filter_rank"
            and any(s.get("accepted", 0) > 0 for s in searches)):
        request = run / "request.json"
        if request.is_file() and ("{" + missing_column[1] + "}") in json.loads(request.read_text())["prompt"]:
            return "native_filter_template_error"
    if searches and error == "RuntimeError: No sources passed relevance filtering" and any(
        s.get("accepted", 0) > 0 for s in searches
    ):
        return "no_relevant_sources"
    if searches and error == "RuntimeError: No admitted evidence available for synthesis" and all(
        s.get("accepted") == 0 for s in searches
    ):
        return "no_admitted_sources"
    # The guarded runtime finalized this case and the shared ledger did not
    # latch a provider/model failure. Unknown pipeline errors are case-local
    # too; the known signatures above are labels, not an allowlist.
    kind = str(error).partition(":")[0]
    if (outcome.get("architecture") in {"deepscholar", "planner_tools", "planner_search_hop",
                                        "planner_search_read", "planner_augmented_hop",
                                        "postfilter_hop", "facet_mot", "facet_mot_outline",
                                        "facet_mot_v2", "facet_mot_v3", "facet_mot_v4", "facet_mot_v4_no_outline", "facet_mot_v5", "simple"}
            and outcome.get("global_budget_enforced") is True
            and outcome.get("retrieval_policy_enforced") is True
            and ledger.get("stage") in {"search", "filter_rank", "synthesis"}
            and kind and kind not in {"GuardError", "ProviderUnavailable"}
            and not kind.endswith(("OSError", "PermissionError", "FileNotFoundError", "MemoryError"))):
        return "pipeline_error"
    return None
