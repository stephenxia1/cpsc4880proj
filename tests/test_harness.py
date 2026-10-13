"""The harness end to end with a scripted model and canned tool results (no GPU, no APIs)."""

import copy

from mot.context import QueryState, query_scope
from mot.policy import ToolPolicy
from mot.systems.harness import MixtureOfToolsSystem
from mot.tools import REFUSED_BUDGET

CONFIG = {
    "type": "mixture_of_tools",
    "budget": {"total": 10, "mode": "shared"},
    "orchestrator": {"model": "qwen3", "max_delegations": 6},
    "roles": {
        "ask_scholar": {"title": "literature specialist", "model": "qwen3", "tools": ["snippet_search"], "max_calls": 3},
        "ask_web": {"title": "web research specialist", "model": "qwen3", "tools": ["google_search", "browse_webpage"], "max_calls": 3},
        "verify": {"model": "qwen3", "tools": ["browse_webpage"]},
    },
    "tools": {"use_browse_agent": False},
}


def _state(system, **kw):
    return QueryState(query_id="q1", problem="How fast did solar grow?", budget_total=system.budget_total,
                      budget_mode=system.budget_mode, **kw)


async def test_orchestrator_delegates_verifies_and_cites_real_sources(fake_backends):
    system = MixtureOfToolsSystem(CONFIG, tool_mode="default")
    state = _state(system, policy=ToolPolicy.build(blocked_urls=["https://blocked.example.org/source"]))
    with query_scope(state):
        result = await system("How fast did solar grow?", "researchqa")

    # The final answer cites a snippet id the web specialist actually retrieved.
    cited = result["final_response"].split('id="')[1].split('"')[0]
    assert state.sources.get(cited)["url"] == "https://example.com/solar"
    assert "grew 30% in 2024" in result["final_response"]

    # The blocked result was dropped before any agent saw it.
    assert all("blocked.example.org" not in s["url"] for s in state.sources.by_id.values())
    calls = [e for e in state.tracer.events if e["kind"] == "tool_call"]
    assert calls[0]["tool"] == "google_search" and calls[0]["removed_by_policy"] == 1
    assert calls[0]["agent"] == "ask_web"

    # One leaf call against the shared budget; specialist and verifier both traced.
    assert result["total_tool_calls"] == 1
    roles = [e["role"] for e in state.tracer.events if e["kind"] == "specialist"]
    assert roles == ["ask_web", "verify"]
    verify = [e for e in state.tracer.events if e.get("role") == "verify"][0]
    assert verify["verdict"] == "SUPPORTED"

    # The orchestrator saw evidence packets, not raw tool output.
    orchestrator_prompts = [p for _, p in fake_backends["llm"] if "You are the lead researcher" in p]
    last = orchestrator_prompts[-1]
    assert "Finding: Solar grew 30% in 2024." in last and "Leaked rubric text" not in last


async def test_disallowed_tool_is_refused_without_spending_budget(fake_backends, monkeypatch):
    system = MixtureOfToolsSystem(CONFIG, tool_mode="default")
    scholar = next(t for t in system.orchestrator.client.tools if t.name == "ask_scholar")
    state = _state(system)
    with query_scope(state):
        out = await scholar('<call_tool name="ask_scholar">solar papers</call_tool>')
    refused = [e for e in state.tracer.events if e.get("refused") == "not_allowed"]
    assert refused and refused[0]["tool"] == "google_search" and refused[0]["agent"] == "ask_scholar"
    assert state.tool_calls_used() == 1  # only the snippet_search call
    assert "Finding: A paper finding." in out.output


async def test_repeated_sub_question_reuses_evidence(fake_backends):
    system = MixtureOfToolsSystem(CONFIG, tool_mode="default")
    web = next(t for t in system.orchestrator.client.tools if t.name == "ask_web")
    state = _state(system)
    with query_scope(state):
        first = await web('<call_tool name="ask_web">How fast did solar grow?</call_tool>')
        n_llm = len(fake_backends["llm"])
        again = await web('<call_tool name="ask_web">how fast  did solar grow?</call_tool>')
    assert len(fake_backends["llm"]) == n_llm  # no second specialist run
    assert again.output.startswith("You already asked this") and first.output.split("\n[")[0] in again.output
    assert state.tool_calls_used() == 1
    assert [e.get("repeat") for e in state.tracer.events if e["kind"] == "specialist"] == [None, True]


async def test_shared_budget_refuses_calls_once_spent(fake_backends):
    config = copy.deepcopy(CONFIG)
    config["budget"]["total"] = 1
    system = MixtureOfToolsSystem(config, tool_mode="default")
    web = next(t for t in system.orchestrator.client.tools if t.name == "ask_web")
    search = next(t for t in web.agent.client.tools if t.name == "google_search")
    state = _state(system)
    with query_scope(state):
        first = await search('<call_tool name="google_search">a</call_tool>')
        second = await search('<call_tool name="google_search">b</call_tool>')
    assert first.documents and not second.documents
    assert second.output == REFUSED_BUDGET
    assert [e.get("refused") for e in state.tracer.events] == [None, "budget"]


async def test_per_agent_budget_gives_each_role_its_own_count(fake_backends):
    config = copy.deepcopy(CONFIG)
    config["budget"] = {"total": 1, "mode": "per_agent"}
    system = MixtureOfToolsSystem(config, tool_mode="default")
    state = _state(system)
    assert state.budget("ask_web") is not state.budget("ask_scholar")
    assert state.budget("ask_web") is state.budget("ask_web")


async def test_browse_refuses_blocked_url(fake_backends):
    system = MixtureOfToolsSystem(CONFIG, tool_mode="default")
    web = next(t for t in system.orchestrator.client.tools if t.name == "ask_web")
    browse = next(t for t in web.agent.client.tools if t.name == "browse_webpage")
    state = _state(system, policy=ToolPolicy.build(blocked_urls=["https://blocked.example.org/source"]))
    with query_scope(state):
        out = await browse('<call_tool name="browse_webpage">https://blocked.example.org/source</call_tool>')
        ok = await browse('<call_tool name="browse_webpage">https://example.com/solar</call_tool>')
    assert out.error == "blocked url" and not fake_backends["mcp"][:-1]
    assert ok.documents[0].text.startswith("Full page")
    assert state.tool_calls_used() == 1


async def test_arxiv_mode_switches_off_the_web_specialist(fake_backends):
    from mot.tools import UnavailableTool

    system = MixtureOfToolsSystem(CONFIG, tool_mode="arxiv")
    tools = {t.name: t for t in system.orchestrator.client.tools}
    assert "ask_web" not in system.orchestrator.system_text
    assert isinstance(tools["ask_web"], UnavailableTool)  # a stray call is refused, not fatal
    out = await tools["ask_web"]('<call_tool name="ask_web">anything</call_tool>')
    assert "not available" in out.output and "ask_scholar" in out.output


async def test_prompt_set_can_override_the_answer_style_per_benchmark(fake_backends):
    asked = {}
    for prompts in ("mot_v1", "mot_v2"):
        system = MixtureOfToolsSystem({**CONFIG, "prompts": prompts}, tool_mode="default")
        with query_scope(_state(system)):
            result = await system("How fast did solar grow?", "researchqa")
        assert "grew 30% in 2024" in result["final_response"]
        asked[prompts] = [p for _, p in fake_backends["llm"] if "You are the lead researcher" in p][-1]
    # v1 copies DR Tulu's short_form for ResearchQA; v2 asks for the long-form report
    assert "short paragraph" in asked["mot_v1"] and "comprehensive" not in asked["mot_v1"]
    assert "comprehensive, evidence-backed answer" in asked["mot_v2"] and "short paragraph" not in asked["mot_v2"]
    assert "three to six delegations" in asked["mot_v2"]


async def test_v3_requires_evidence_and_cite_tags_only(fake_backends):
    system = MixtureOfToolsSystem({**CONFIG, "prompts": "mot_v3"}, tool_mode="default")
    with query_scope(_state(system)):
        result = await system("How fast did solar grow?", "sqav2")
    assert "<cite" in result["final_response"]
    asked = [p for _, p in fake_backends["llm"] if "You are the lead researcher" in p][-1]
    assert "Always delegate before answering" in asked and "(Smith et al., 2023)" in asked


async def test_citation_check_revises_invented_ids_then_drops_leftovers(fake_backends, monkeypatch):
    import conftest

    original = conftest.scripted_reply
    turns = []

    def reply(prompt):
        if "Your answer cites ids that are not in the evidence: deadbeef-9" in prompt:
            turns.append("revision")  # continues after the "<answer>" prefix, as a real model does
            real = conftest.SNIPPET_ID.findall(prompt)[-1]
            return f'Solar capacity <cite id="{real}">grew 30% in 2024</cite>. <cite id="a1b2c3d4-0">Still made up.</cite></answer>'
        out = original(prompt)
        if "You are the lead researcher" not in prompt or not out.startswith("<answer>"):
            return out
        turns.append("first")
        return out.replace("</answer>", ' <cite id="deadbeef-9">Made up.</cite></answer>')

    monkeypatch.setattr(conftest, "scripted_reply", reply)
    config = {**CONFIG, "prompts": "mot_v4", "orchestrator": {**CONFIG["orchestrator"], "citation_check": True}}
    system = MixtureOfToolsSystem(config, tool_mode="default")
    state = _state(system)
    with query_scope(state):
        result = await system("How fast did solar grow?", "researchqa")

    assert turns == ["first", "revision"]
    assert result["unknown_ids_first_answer"] == 1 and result["unknown_ids_dropped"] == 1
    final = result["final_response"]
    assert "grew 30% in 2024" in final and "Still made up." in final  # text kept
    assert "deadbeef" not in final and "a1b2c3d4" not in final  # invented ids gone
    cited = [i for ids, _ in __import__("mot.citations", fromlist=["parse_cites"]).parse_cites(final) for i in ids]
    assert cited and all(state.sources.get(i) for i in cited)


async def test_citation_check_leaves_a_clean_answer_alone(fake_backends):
    config = {**CONFIG, "prompts": "mot_v4", "orchestrator": {**CONFIG["orchestrator"], "citation_check": True}}
    system = MixtureOfToolsSystem(config, tool_mode="default")
    with query_scope(_state(system)):
        result = await system("How fast did solar grow?", "researchqa")
    assert result["unknown_ids_first_answer"] == 0 and "citation_revision_text" not in result
    assert "grew 30% in 2024" in result["final_response"]
