"""Provider check before model loading; physical attempts are fully charged."""
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json

from .budget import GuardError, Ledger
from .retrieval import Retrieval


def probe(request, limits, query, output, *, bundle_digest, client=None, corpus="arxiv", s2_key=None,
          openalex_key=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(limits)
    retrieval = Retrieval(request, ledger, client=client, corpus=corpus, s2_key=s2_key,
                          openalex_key=openalex_key)
    state = {
        "bundle_sha256": bundle_digest,
        "query_sha256": hashlib.sha256(query.encode()).hexdigest(),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "status": "failed",
        "max_results": 50,
        "corpus": corpus,
    }
    with output.open("x") as file:
        try:
            frame = retrieval.search("ARXIV", query, 50)
            # Empty, well-formed results still establish API availability;
            # report quality/source sufficiency remain the pipeline's job.
            state.update(status="completed", admitted_count=len(frame))
        except Exception as exc:
            state["error_type"] = type(exc).__name__
        finally:
            state.update(
                completed_at=datetime.now(timezone.utc).isoformat(),
                resources=ledger.snapshot(), audit=retrieval.audit,
            )
            json.dump(state, file, indent=2)
            file.write("\n")
    return state


def validate(state, limits, bundle_digest):
    if state.get("bundle_sha256") != bundle_digest or state.get("status") != "completed":
        raise GuardError("Provider preflight failed or belongs to another release")
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(state["completed_at"])).total_seconds()
    if not 0 <= age <= 1200:
        raise GuardError("Provider preflight is stale")
    resources = state["resources"]
    if (resources["limits"] != asdict(limits) or resources["model_calls"] != 0
            # One search, plus a timeout retry (arXiv) or rate-limit retries (Semantic Scholar).
            or not 1 <= resources["retrieval_calls"] <= 9 or resources["charged_tokens"] != 0
            or resources["fatal"] is not None):
        raise GuardError("Invalid provider preflight accounting")
    return state
