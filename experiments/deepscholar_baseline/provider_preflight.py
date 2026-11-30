"""Provider check before model loading; physical attempts are fully charged."""
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json

from .budget import GuardError, Ledger
from .retrieval import ARXIV_MAX_ATTEMPTS, Retrieval


def probe(request, limits, query, output, *, bundle_digest, client=None, shared_state_dir=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(limits)
    retrieval = Retrieval(request, ledger, client=client, shared_state_dir=shared_state_dir)
    state = {
        "bundle_sha256": bundle_digest,
        "query_sha256": hashlib.sha256(query.encode()).hexdigest(),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "status": "failed",
        "max_results": 50,
    }
    with output.open("x") as file:
        try:
            frame = retrieval.search("ARXIV", query, 50)
            # Empty, well-formed results still establish API availability;
            # report quality/source sufficiency remain the pipeline's job.
            state.update(status="completed", admitted_count=len(frame),
                         access_mode="network" if ledger.retrieval_calls else "cache",
                         live_availability_verified=ledger.retrieval_calls > 0)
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
            or resources["retrieval_calls"] not in range(0, ARXIV_MAX_ATTEMPTS + 1)
            or resources["charged_tokens"] != 0
            or resources["fatal"] is not None):
        raise GuardError("Invalid provider preflight accounting")
    if resources["retrieval_calls"] == 0 and not any(
            event.get("kind") == "retrieval_cache_hit" for event in resources["events"]):
        raise GuardError("Cache-only preflight requires an audited cache hit")
    return state
