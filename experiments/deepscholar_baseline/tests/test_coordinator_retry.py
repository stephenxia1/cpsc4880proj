"""Strict coordinator schemas and sampled retries for malformed coordinator replies.

In the matched-300k-hopq-*-v1 study, temperature-0 coordinator replies failed whole cells:
an objective ran to the 4,096-token cap (planner, hop router), or the planner named a
workflow that does not exist. Both replicates failed identically, because a plain retry
repeats a temperature-0 reply.
"""
import json

import httpx
import pytest
from pydantic import ValidationError

from experiments.deepscholar_baseline.comparison import (
    OBJECTIVE_MAX_CHARS, RETRY_SAMPLING, Plan, hop_choice_schema,
)
from .test_citation_hop import HopBackend, chain_provider, run_hop_arm
from .test_comparison import MatchedBackend

TRUNCATED = '{"tasks": [{"workflow": "broad", "objective": "' + "and more " * 50


def test_coordinator_schemas_are_strict():
    schema = Plan.model_json_schema()
    task = schema["$defs"]["Task"]["properties"]
    assert task["workflow"]["enum"] == ["broad", "mechanism", "contrast"]
    assert (task["objective"]["minLength"], task["objective"]["maxLength"]) == (1, OBJECTIVE_MAX_CHARS)
    hop = hop_choice_schema(2).model_json_schema()["properties"]
    assert hop["workflow"]["enum"] == ["broad", "mechanism", "contrast"]
    assert hop["objective"]["maxLength"] == OBJECTIVE_MAX_CHARS and hop["seed_id"]["enum"] == [0, 1]
    for bad in ({"workflow": "comparison", "objective": "x"},
                {"workflow": "broad", "objective": "x" * (OBJECTIVE_MAX_CHARS + 1)},
                {"workflow": "broad", "objective": ""}):
        with pytest.raises(ValidationError):
            Plan.model_validate({"tasks": [bad]})


class PlannerBackend(MatchedBackend):
    """Returns scripted planner replies in order, then the normal valid plan."""

    def __init__(self, replies):
        super().__init__()
        self.replies, self.planner_bodies = list(replies), []

    def __call__(self, request):
        response = super().__call__(request)
        if not request.url.path.endswith("/chat/completions"):
            return response
        body = json.loads(request.content)
        if '"tasks"' not in json.dumps(body.get("response_format", {})):
            return response
        self.planner_bodies.append(body)
        if self.replies:
            data = response.json()
            data["choices"][0]["message"]["content"] = self.replies.pop(0)
            return httpx.Response(200, json=data)
        return response


def run_mot(tmp_path, backend):
    return run_hop_arm(tmp_path, "matched_mot.yaml", backend, chain_provider())


def audit_of(output):
    return json.loads((output / "profile-metrics.json").read_text())["comparison_audit"]


@pytest.mark.parametrize("reply, reason", [
    (TRUNCATED, "json_invalid"),
    (json.dumps({"tasks": [{"workflow": "comparison", "objective": "x"}]}), "literal_error"),
    (json.dumps({"tasks": [{"workflow": "broad", "objective": "x" * (OBJECTIVE_MAX_CHARS + 1)}]}),
     "string_too_long"),
    (json.dumps({"tasks": [{"workflow": "broad", "objective": "   "}]}), "Invalid specialist task"),
    # What a runaway looks like when the decoder enforces maxLength: valid JSON, a full objective.
    (json.dumps({"tasks": [{"workflow": "broad", "objective": "x" * OBJECTIVE_MAX_CHARS}]}),
     "Objective reached the length cap"),
])
def test_malformed_plan_is_retried_with_a_sampled_reply(tmp_path, reply, reason):
    backend = PlannerBackend([reply])
    outcome, output = run_mot(tmp_path, backend)
    assert outcome["status"] == "completed", outcome["error"]
    first, retry = backend.planner_bodies[:2]
    assert first["temperature"] == 0 and "seed" not in first
    assert {k: retry[k] for k in RETRY_SAMPLING[0]} == RETRY_SAMPLING[0]
    assert {"round": 1, "retry": "planner", "attempts": 2, "reasons": [reason]} in audit_of(output)
    # Round 2's planner was valid at temperature 0: no retry, no sampling.
    assert backend.planner_bodies[2]["temperature"] == 0
    assert sum(1 for a in audit_of(output) if "retry" in a) == 1


def test_retries_stop_after_two_samples_and_the_error_is_kept(tmp_path):
    backend = PlannerBackend([TRUNCATED] * 3)
    outcome, output = run_mot(tmp_path, backend)
    assert outcome["status"] == "failed"
    assert "validation error for Plan" in outcome["error"]
    assert [b.get("seed") for b in backend.planner_bodies] == [None, 1, 2]
    assert {"round": 1, "retry": "planner", "attempts": 3, "gave_up": True,
            "reasons": ["json_invalid"] * 3} in audit_of(output)
    assert not (output / "intro.md").exists()


def test_valid_replies_are_never_resampled(tmp_path):
    backend = PlannerBackend([])
    outcome, output = run_mot(tmp_path, backend)
    assert outcome["status"] == "completed"
    assert all(b["temperature"] == 0 and "seed" not in b for b in backend.planner_bodies)
    assert not any("retry" in a for a in audit_of(output))


class RunawayRouter(HopBackend):
    """The first hop-router reply runs on and is cut off; later replies are valid."""

    def __init__(self):
        super().__init__()
        self.router_bodies = []

    def __call__(self, request):
        response = super().__call__(request)
        if request.url.path.endswith("/chat/completions"):
            body = json.loads(request.content)
            if '"seed_id"' in json.dumps(body.get("response_format", {})):
                self.router_bodies.append(body)
                if len(self.router_bodies) == 1:
                    data = response.json()
                    data["choices"][0]["message"]["content"] = (
                        '{"seed_id": 0, "workflow": "broad", "objective": "' + "limits " * 80)
                    return httpx.Response(200, json=data)
        return response


def test_runaway_hop_choice_is_retried(tmp_path):
    backend = RunawayRouter()
    outcome, output = run_hop_arm(tmp_path, "matched_mot_hop_d1.yaml", backend, chain_provider())
    assert outcome["status"] == "completed", outcome["error"]
    assert backend.router_bodies[1]["seed"] == 1
    assert {"round": 2, "hop_step": 1, "retry": "hop_router", "attempts": 2,
            "reasons": ["json_invalid"]} in audit_of(output)
    # The fixture's single search result is the only depth-0 seed, so one hop follows it.
    hops = [a for a in audit_of(output) if a.get("executed_tool") == "citation_hop"]
    assert [h["hop_step"] for h in hops] == [1]
