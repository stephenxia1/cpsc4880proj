import os
import re
import sys
import tempfile
from pathlib import Path

import pytest

# Before mot.env is imported: no network for tokenizers, caches in a temp dir.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ["MOT_CACHE_DIR"] = tempfile.mkdtemp(prefix="mot-test-cache-")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mot import env  # noqa: E402,F401
from dr_agent.client import LLMToolClient  # noqa: E402
from dr_agent.tool_interface.mcp_tools import MCPMixin  # noqa: E402

SNIPPET_ID = re.compile(r"<snippet id=([0-9a-f]{8}-\d+)>")


def agent_turns(prompt: str) -> str:
    """The text the agent has generated so far (its turns and tool outputs).

    dr_agent renders messages with the model's chat template when the tokenizer is cached
    (Qwen3: "<|im_start|>assistant"), else as "System: ...\\n\\nUser: ...\\n\\nAssistant:".
    """
    cut = max(prompt.rfind("<|im_start|>assistant"), prompt.rfind("Assistant:"))
    return prompt[cut:] if cut >= 0 else prompt


def scripted_reply(prompt: str) -> str:
    """A fake model that plays every role, keyed on its system prompt."""
    tail = agent_turns(prompt)
    turns = tail.count("</tool_output>")
    ids = SNIPPET_ID.findall(tail)
    if "You are the lead researcher" in prompt:
        if turns == 0:
            return '<think>Ask the web specialist.</think><call_tool name="ask_web">How fast did solar grow in 2024?</call_tool>'
        if turns == 1:
            return f'<call_tool name="verify">Solar grew 30% in 2024 ||| {ids[-1]}</call_tool>'
        return f'<answer>Solar capacity <cite id="{ids[-1]}">grew 30% in 2024</cite>.</answer>'
    if "You are the web research specialist" in prompt:
        if turns == 0:
            return '<call_tool name="google_search">solar growth 2024</call_tool>'
        return f'<answer><cite id="{ids[0]}">Solar grew 30% in 2024.</cite></answer>'
    if "You are the literature specialist" in prompt:
        if turns == 0:
            return '<call_tool name="google_search">should be refused</call_tool>'
        if turns == 1:
            return '<call_tool name="snippet_search">solar papers</call_tool>'
        return f'<answer><cite id="{ids[-1]}">A paper finding.</cite></answer>'
    if "Check whether the source supports the claim" in prompt:
        return '<answer>SUPPORTED "Solar grew 30% in 2024."</answer>'
    if "research assistant who answers questions" in prompt:  # DR Tulu's single agent
        if turns == 0:
            return '<call_tool name="google_search">solar growth 2024</call_tool>'
        return f'<answer><cite id="{ids[0]}">Solar grew 30% in 2024.</cite></answer>'
    if "We are searching on the internet" in prompt:  # DR Tulu's page reader
        return "Cleaned webpage text:\nSolar grew 30% in 2024."
    return "<answer>unscripted</answer>"


def fake_mcp_result(tool_name: str, params: dict) -> dict:
    if tool_name == "serper_google_webpage_search":
        return {
            "organic": [
                {"title": "Solar report 2024", "link": "https://example.com/solar", "snippet": "Solar grew 30% in 2024."},
                {"title": "The blocked source", "link": "https://blocked.example.org/source?utm_source=x", "snippet": "Leaked rubric text."},
            ]
        }
    if tool_name == "semantic_scholar_snippet_search":
        return {"data": [{"snippet": {"text": "A paper finding."}, "paper": {"title": "A Paper"}}]}
    if tool_name == "jina_fetch_webpage_content":
        return {"success": True, "content": "Full page. Solar grew 30% in 2024.", "title": "Solar page"}
    if tool_name == "crawl4ai_fetch_webpage_content":
        return {"success": True, "url": params["url"], "markdown": "Full page. Solar grew 30% in 2024."}
    return {"error": f"unexpected tool {tool_name}"}


@pytest.fixture
def fake_backends(monkeypatch):
    """Scripted model replies and canned MCP tool results; records every call."""
    calls = {"llm": [], "mcp": []}

    async def fake_generate(self, prompt, stop_sequences=None, **kwargs):
        calls["llm"].append((self.model_name, prompt))
        return scripted_reply(prompt)

    async def fake_mcp(self, tool_name, params):
        calls["mcp"].append((tool_name, params))
        return fake_mcp_result(tool_name, params)

    async def no_schema(self):
        return None

    monkeypatch.setattr(LLMToolClient, "_generate_single_response_vllm", fake_generate)
    monkeypatch.setattr(MCPMixin, "_execute_mcp_call", fake_mcp)
    monkeypatch.setattr(MCPMixin, "_fetch_mcp_tool_schema", no_schema)
    return calls


def needs_upstream():
    return pytest.mark.skipif(
        not (env.DR_TULU_AGENT_DIR / "workflows" / "auto_search_sft.py").exists(),
        reason="third_party/dr-tulu not fetched (set MOT_THIRD_PARTY or run scripts/setup/fetch_third_party.sh)",
    )
