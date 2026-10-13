"""The single-agent baseline: DR Tulu's search agent with all three tools.

Prompts, the answer fallback and output post-processing come straight from DR Tulu's
AutoReasonSearchWorkflow; only tool construction is replaced so every tool call passes
through PolicyTool.
"""

from typing import Any, Dict

from dr_agent.client import LLMToolClient

from .. import context, endpoints, upstream
from ..citation_check import check_citations
from ..toolkit import ToolSettings, build_leaf_tools
from .harness import FinalAnswerAgent

# DR Tulu picks its answer instructions by dataset name; one name per instruction style.
UPSTREAM_NAME_FOR_STYLE = {"long_form": "sqav2", "short_form": "researchqa", "exact_answer": "simpleqa"}


def _workflow_class(settings: ToolSettings):
    up = upstream.auto_search()

    class Workflow(up.AutoReasonSearchWorkflow):
        def setup_components(self, *args, **kwargs) -> None:
            cfg = self.configuration
            tools = build_leaf_tools(settings)
            self.search_tool = tools["snippet_search"]
            self.search_tool2 = tools["google_search"]
            self.composed_browse_tool = tools["browse_webpage"]
            with LLMToolClient(
                model_name=cfg.search_agent_model_name,
                tokenizer_name=cfg.search_agent_tokenizer_name,
                base_url=cfg.search_agent_base_url,
                api_key=cfg.search_agent_api_key,
            ) as client:
                self.search_agent = up.SearchAgent(
                    client=client,
                    tools=[self.search_tool, self.search_tool2, self.composed_browse_tool],
                    prompt_version=cfg.prompt_version,
                )
                self.answer_agent = up.AnswerAgent(client=client, prompt_version=cfg.prompt_version)

    return Workflow


class SingleAgentSystem:
    """Config keys:

    model: endpoint alias for the search agent (drtulu, qwen3, openai:<model>).
    max_tool_calls, temperature, max_tokens: generation settings (paper eval: 10, 1.0, 32000).
    tools: ToolSettings fields.
    answer_styles: {benchmark dataset name: long_form | short_form | exact_answer}, overriding
        DR Tulu's choice of answer instructions (the harness's prompt sets can do the same, so a
        fair comparison gives both the same instructions).
    citation_check: the harness's citation check (mot/citation_check.py) on the final answer.
    """

    def __init__(self, config: Dict[str, Any], tool_mode: str):
        settings = ToolSettings.from_dict({**config.get("tools", {}), "tool_mode": tool_mode})
        model = endpoints.resolve(config["model"])
        overrides = {
            "search_agent_base_url": model.base_url,
            "search_agent_model_name": model.model,
            "search_agent_tokenizer_name": model.tokenizer or model.model,
            "search_agent_api_key": model.api_key,
            "search_agent_max_tool_calls": config.get("max_tool_calls", 10),
            "search_agent_temperature": config.get("temperature", 1.0),
            "search_agent_max_tokens": config.get("max_tokens", 32000),
            # Recorded in the workflow config for reference; the tools come from ToolSettings.
            "use_browse_agent": settings.use_browse_agent,
            "search_tool_name": settings.search_tool_name,
            "browse_tool_name": settings.browse_tool_name,
            "mcp_port": endpoints.mcp_port(),
        }
        self.workflow = _workflow_class(settings)(
            configuration=upstream.default_config_path(), skip_service_check=True, **overrides
        )
        self.answer_styles: Dict[str, str] = dict(config.get("answer_styles", {}))
        self.citation_check = bool(config.get("citation_check", False))
        self.gen = {"temperature": overrides["search_agent_temperature"], "max_tokens": overrides["search_agent_max_tokens"]}

    async def __call__(self, problem: str, dataset_name: str) -> Dict[str, Any]:
        style = self.answer_styles.get(dataset_name)
        name = UPSTREAM_NAME_FOR_STYLE[style] if style else dataset_name
        result = await self.workflow(problem=problem, dataset_name=name, verbose=False)
        state = context.current()
        if self.citation_check and state is not None:
            # The revision turn sees what the search agent saw: its system prompt, the question
            # with its answer instructions, and its transcript (plus the forced answer, if any).
            agent = self.workflow.answer_agent
            messages = agent.prompt(question=problem, history="", dataset_name=name)
            reviser = FinalAnswerAgent(client=agent.client, system_text=messages[0]["content"])
            traces = result["full_traces"]
            history = traces.generated_text
            if "total_tool_calls" not in result and traces.tool_calls:  # the AnswerAgent answered
                history = traces.tool_calls[0]["generated_text"] + history
            final, info = await check_citations(reviser, messages[1]["content"], history, result["final_response"], state, self.gen)
            result = {**result, "final_response": final, **info}
        return result
