"""Mixture-of-tools harness: an orchestrator that delegates to tool-restricted specialists.

The orchestrator has no search tools. Its "tools" are specialists, each a dr_agent agent
loop limited to a slice of the leaf tools. A specialist answers with findings cited to
snippet ids; the orchestrator sees only those findings with their quotes and sources (the
evidence packets), never raw pages, and cites the same ids in its final answer. All
agents in one query draw on one tool-call budget (or one per role, for the H4 variant).
"""

import asyncio
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from dr_agent.agent_interface import BaseAgent
from dr_agent.tool_interface.base import BaseTool
from dr_agent.tool_interface.data_types import ToolOutput

from .. import context, endpoints
from ..citations import drop_unknown_cites, extract_answer, parse_cites
from ..toolkit import LEAF_TOOLS, ToolSettings, build_leaf_tools
from ..tools import TOOL_PARSER, UnavailableTool, _parse

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"
_SNIPPET_ID = re.compile(r"[0-9a-f]{8}-\d+")


@lru_cache(maxsize=None)
def load_prompts(name: str) -> Dict[str, Any]:
    with open(PROMPTS_DIR / f"{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def instruction_style(dataset_name: Optional[str]) -> Optional[str]:
    """Which answer instructions to append, chosen as DR Tulu's SearchAgent chooses them."""
    if dataset_name in ("2wiki", "simpleqa", "browsecomp", "webwalker", "hle", "dsqa"):
        return "exact_answer"
    if dataset_name in ("sqav2", "genetic_diseases_qa"):
        return "long_form"
    if dataset_name in ("healthbench", "deep_research_bench", "researchqa"):
        return "short_form"
    return None


def answer_text(text: str) -> str:
    """The <answer> body without DR Tulu's \\boxed extraction (specialist reports are lists)."""
    if "</think>" in text:
        text = "".join(text.split("</think>")[1:])
    if "<answer>" in text:
        text = text.split("<answer>")[1].split("</answer>")[0]
    return text.strip()


@dataclass
class PromptedAgent(BaseAgent):
    system_text: str = ""

    def prompt(self, question: str) -> List[Dict[str, str]]:
        return [
            {"role": "system", "content": self.system_text},
            {"role": "user", "content": question},
        ]


@dataclass
class FinalAnswerAgent(BaseAgent):
    """Forces an answer when the orchestrator stops without one (mirrors DR Tulu's AnswerAgent)."""

    system_text: str = ""
    nudge: str = ""

    def prompt(self, question: str, history: str, nudge: Optional[str] = None) -> List[Dict[str, str]]:
        return [
            {"role": "system", "content": self.system_text},
            {"role": "user", "content": question},
            {"role": "assistant", "content": history},
            {"role": "user", "content": nudge or self.nudge},
        ]


def unknown_cite_ids(answer: str, sources: "context.SourceRegistry") -> List[str]:
    """Cited ids that no tool retrieved in this query, in order, without repeats."""
    ids = [i for cited, _ in parse_cites(answer) for i in cited]
    return list(dict.fromkeys(i for i in ids if not sources.get(i)))


def _budget_note(state: Optional["context.QueryState"], agent: str) -> str:
    if state is None or state.budget_total is None:
        return ""
    budget = state.budget(agent)
    whose = "Team budget" if state.budget_mode == "shared" else f"{agent} budget"
    return f"\n[{whose}: {budget.used} of {budget.total} searches and page reads used.]"


def evidence_packets(report: str, sources: "context.SourceRegistry", new_ids: List[str], fallback: int = 6) -> Dict[str, List[str]]:
    """{snippet id: findings} from a specialist's cited report.

    If the report cites nothing usable, fall back to the sources the specialist read in this
    call, without findings, so the orchestrator still has ids it can cite.
    """
    packets: Dict[str, List[str]] = {}
    for ids, finding in parse_cites(report):
        for sid in ids:
            if sources.get(sid):
                packets.setdefault(sid, [])
                if finding and finding not in packets[sid]:
                    packets[sid].append(finding)
    if not packets:
        for sid in new_ids[:fallback]:
            packets[sid] = []
    return packets


def format_packets(packets: Dict[str, List[str]], sources: "context.SourceRegistry") -> str:
    if not packets:
        return "The specialist found no usable evidence."
    blocks = []
    if not any(packets.values()):
        blocks.append("The specialist did not cite its findings. These are the sources it read:")
    for sid, findings in packets.items():
        source = sources.get(sid)
        lines = [f"<snippet id={sid}>"]
        lines += [f"Finding: {f}" for f in findings]
        lines.append("Source: " + (source["title"] or "untitled") + (f" ({source['url']})" if source["url"] else ""))
        if source["text"]:
            lines.append("Quote: " + " ".join(source["text"].split())[:600])
        lines.append("</snippet>")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


class _DelegateTool(BaseTool):
    def __init__(self, name: str, agent: PromptedAgent, gen: Dict[str, Any], timeout: int):
        super().__init__(tool_parser=TOOL_PARSER, timeout=timeout, name=name)
        self.agent = agent
        self.gen = gen

    def _reply(self, call_id: str, text: str, start: float, error: str = "", raw: Optional[Dict] = None) -> ToolOutput:
        return ToolOutput(
            tool_name=self.name, output=text, called=True, error=error,
            runtime=time.time() - start, call_id=call_id, raw_output=raw,
        )

    async def _run(self, question: str, max_tool_calls: int):
        with context.agent_scope(self.name):
            return await asyncio.wait_for(
                self.agent(question=question, max_tool_calls=max_tool_calls, **self.gen),
                timeout=self.timeout,
            )

    def _format_output(self, output: ToolOutput) -> str:
        return output.output

    def _generate_tool_schema(self) -> Dict[str, Any]:
        return {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}


class SpecialistTool(_DelegateTool):
    def __init__(self, name: str, agent: PromptedAgent, max_calls: int, gen: Dict[str, Any], timeout: int = 1800):
        super().__init__(name, agent, gen, timeout)
        self.max_calls = max_calls

    async def __call__(self, tool_input) -> ToolOutput:
        start, call_id = time.time(), self._generate_call_id()
        call = _parse(self, tool_input)
        question = call.content.strip() if call else ""
        if not question:
            return self._reply(call_id, "No sub-question given. Put it inside the call tags.", start, "no query")
        state = context.current()
        key = (self.name, " ".join(question.lower().split()))
        if state is not None and key in state.answered:
            # Small models re-ask the same sub-question; rerunning it would only spend budget.
            state.tracer.log("specialist", role=self.name, question=question[:500], repeat=True)
            return self._reply(
                call_id, "You already asked this; the evidence was:\n" + state.answered[key] + _budget_note(state, self.name), start
            )
        before = set(state.sources.by_id) if state else set()
        try:
            result = await self._run(question, self.max_calls)
        except Exception as e:  # a failed specialist should not end the whole query
            if state:
                state.tracer.log("specialist", role=self.name, question=question[:500], error=repr(e))
            return self._reply(call_id, f"The {self.name} specialist failed: {e}", start, repr(e))
        report = answer_text(result.generated_text)
        if state is None:
            return self._reply(call_id, report, start)
        new_ids = [i for i in state.sources.by_id if i not in before]
        packets = evidence_packets(report, state.sources, new_ids)
        state.tracer.log(
            "specialist", role=self.name, question=question[:500],
            latency_s=round(time.time() - start, 3), total_tokens=result.total_tokens,
            tool_calls=result.tool_call_count, stopped_reason=result.stopped_reason,
            n_evidence=len(packets), cited=any(packets.values()),
        )
        evidence = format_packets(packets, state.sources)
        state.answered[key] = evidence
        return self._reply(
            call_id, evidence + _budget_note(state, self.name), start,
            raw={"question": question, "report": report, "evidence_ids": list(packets)},
        )


class VerifyTool(_DelegateTool):
    def __init__(self, agent: PromptedAgent, prompts: Dict[str, Any], gen: Dict[str, Any], timeout: int = 900):
        super().__init__("verify", agent, gen, timeout)
        self.prompts = prompts

    async def __call__(self, tool_input) -> ToolOutput:
        start, call_id = time.time(), self._generate_call_id()
        call = _parse(self, tool_input)
        content = call.content.strip() if call else ""
        claim, sep, sid = content.rpartition("|||")
        if not sep:  # tolerate a missing separator if the content ends with an id
            match = list(_SNIPPET_ID.finditer(content))
            claim, sid = (content[: match[-1].start()], match[-1].group()) if match else (content, "")
        claim, sid = claim.strip(), sid.strip()
        state = context.current()
        source = state.sources.get(sid) if (state and sid) else None
        if not claim or source is None:
            return self._reply(
                call_id,
                f"Unknown snippet id {sid!r}. Give the claim, then |||, then an id from the evidence.",
                start, "bad input",
            )
        can_browse = bool(source["url"]) and state.policy.may_browse(source["url"])
        task = self.prompts["verifier_task"].format(
            claim=claim, title=source["title"] or "untitled", url=source["url"] or "none",
            text=" ".join(source["text"].split())[:2000],
            hint=self.prompts["verifier_hint_browse" if can_browse else "verifier_hint_no_url"],
        )
        try:
            result = await self._run(task, 1 if can_browse else 0)
        except Exception as e:
            state.tracer.log("specialist", role="verify", question=claim[:500], error=repr(e))
            return self._reply(call_id, f"The verifier failed: {e}", start, repr(e))
        verdict = answer_text(result.generated_text) or "UNSUPPORTED (no verdict returned)"
        state.tracer.log(
            "specialist", role="verify", question=claim[:500], snippet_id=sid,
            latency_s=round(time.time() - start, 3), total_tokens=result.total_tokens,
            tool_calls=result.tool_call_count, verdict=verdict.split()[0] if verdict else "",
        )
        return self._reply(
            call_id, f"<verdict id={sid}>\n{verdict}\n</verdict>" + _budget_note(state, self.name), start,
            raw={"claim": claim, "snippet_id": sid, "verdict": verdict},
        )


def _gen(cfg: Dict[str, Any], defaults: Dict[str, Any]) -> Dict[str, Any]:
    return {k: cfg.get(k, v) for k, v in defaults.items()}


class MixtureOfToolsSystem:
    """Config keys (see configs/systems/mot_qwen3.yaml):

    orchestrator: model, max_delegations, temperature, max_tokens
    roles: {ask_scholar|ask_web|verify: {model, tools, max_calls, title, temperature, max_tokens}}
    budget: total (leaf tool calls per query), mode ("shared" or "per_agent")
    arxiv_mode_drop: roles switched off on arXiv-only benchmarks (default [ask_web])
    tools: ToolSettings fields; prompts: prompt file name in mot/prompts
    """

    def __init__(self, config: Dict[str, Any], tool_mode: str):
        self.prompts = load_prompts(config.get("prompts", "mot_v1"))
        settings = ToolSettings.from_dict({**config.get("tools", {}), "tool_mode": tool_mode})
        leaf = build_leaf_tools(settings, label_browsed_pages=True)
        budget = config.get("budget", {})
        self.budget_total: Optional[int] = budget.get("total", 10)
        self.budget_mode: str = budget.get("mode", "shared")

        roles = dict(config["roles"])
        if tool_mode == "arxiv":
            for name in config.get("arxiv_mode_drop", ["ask_web"]):
                roles.pop(name, None)

        delegates: List[BaseTool] = []
        for name, role in roles.items():
            allowed = list(role["tools"])
            tools = [leaf[t] for t in allowed] + [UnavailableTool(t, allowed) for t in LEAF_TOOLS if t not in allowed]
            system_text = self.prompts["specialist_system"].format(
                role_title=role.get("title", name.replace("_", " ")),
                max_calls=role.get("max_calls", 4),
                tools="\n\n".join(f"{i}. {self.prompts['tools'][t]}" for i, t in enumerate(allowed, 1)),
            )
            agent = PromptedAgent(client=endpoints.client(role["model"]), tools=tools, system_text=system_text)
            gen = _gen(role, {"temperature": 1.0, "max_tokens": 32000})
            if name == "verify":
                delegates.append(VerifyTool(agent, self.prompts, gen))
            else:
                delegates.append(SpecialistTool(name, agent, role.get("max_calls", 4), gen))

        names = [d.name for d in delegates]
        # Leaf tools and switched-off roles answer with a refusal instead of ending the turn.
        dropped = [n for n in config["roles"] if n not in names]
        delegates += [UnavailableTool(t, names) for t in (*LEAF_TOOLS, *dropped)]
        orch = config["orchestrator"]
        system_text = self.prompts["orchestrator_system"].format(
            specialists="\n\n".join(f"{i}. {self.prompts['specialists'][n]}" for i, n in enumerate(names, 1)),
            budget=self.budget_total if self.budget_total is not None else "an unlimited number of",
        )
        client = endpoints.client(orch["model"])
        self.orchestrator = PromptedAgent(client=client, tools=delegates, system_text=system_text)
        self.finalizer = FinalAnswerAgent(client=client, system_text=system_text, nudge=self.prompts["final_answer_nudge"])
        self.max_delegations = orch.get("max_delegations", 8)
        # citation_check: one revision turn when the answer cites ids nobody retrieved (or cites
        # nothing despite evidence), then any ids still unknown are dropped from the answer.
        self.citation_check = bool(orch.get("citation_check", False))
        self.orch_gen = _gen(orch, {"temperature": 1.0, "max_tokens": 32000})

    async def _check_citations(self, question: str, history: str, final: str, state: "context.QueryState"):
        """(answer, trace fields). One revision turn if the answer cites unknown ids, or cites
        nothing although specialists returned evidence; then unknown ids are dropped."""
        bad = unknown_cite_ids(final, state.sources)
        uncited = not parse_cites(final) and bool(state.sources.by_id)
        info: Dict[str, Any] = {"unknown_ids_first_answer": len(bad), "uncited_first_answer": uncited}
        if bad or uncited:
            problem = (f"cites ids that are not in the evidence: {', '.join(bad[:20])}" if bad
                       else "cites none of the evidence")
            nudge = self.prompts["citation_revision_nudge"].format(problem=problem)
            revised = await self.finalizer(
                question=question, history=history, nudge=nudge, generation_prefix="<answer>", **self.orch_gen
            )
            final = extract_answer(revised.generated_text)
            info["citation_revision_text"] = revised.generated_text
        final, dropped = drop_unknown_cites(final, state.sources.get)
        info["unknown_ids_dropped"] = dropped
        state.tracer.log("citation_check", role="orchestrator", **{k: v for k, v in info.items() if k != "citation_revision_text"},
                         revised=bool(bad or uncited))
        return final, info

    async def __call__(self, problem: str, dataset_name: str) -> Dict[str, Any]:
        # A prompt set can override DR Tulu's choice per benchmark (answer_styles in the yaml).
        style = self.prompts.get("answer_styles", {}).get(dataset_name) or instruction_style(dataset_name)
        question = problem + ("\n\n" + self.prompts["answer_instructions"][style] if style else "")
        with context.agent_scope("orchestrator"):
            result = await self.orchestrator(question=question, max_tool_calls=self.max_delegations, **self.orch_gen)
            extra: Dict[str, Any] = {}
            if "<answer>" in result.generated_text:
                final = extract_answer(result.generated_text)
            else:
                forced = await self.finalizer(
                    question=question, history=result.generated_text, generation_prefix="<answer>", **self.orch_gen
                )
                final = extract_answer(forced.generated_text)
                extra["forced_answer_text"] = forced.generated_text
            state = context.current()
            if self.citation_check and state is not None:
                history = result.generated_text
                if "forced_answer_text" in extra:
                    history += "<answer>" + extra["forced_answer_text"]
                final, check = await self._check_citations(question, history, final, state)
                extra.update(check)
        state = context.current()
        if state is not None:
            state.tracer.log(
                "agent_run", role="orchestrator", total_tokens=result.total_tokens,
                delegations=result.tool_call_count, stopped_reason=result.stopped_reason,
                forced_answer=bool(extra),
            )
        return {
            "final_response": final,
            "full_traces": result,
            "total_tool_calls": state.tool_calls_used() if state else None,
            "delegations": result.tool_call_count,
            **extra,
        }
