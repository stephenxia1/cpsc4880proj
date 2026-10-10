"""Model aliases used in system configs, resolved to the vLLM servers a job started."""

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

from dr_agent.client import LLMToolClient


@dataclass(frozen=True)
class Endpoint:
    model: str  # the name vLLM serves it under (scripts/slurm/serve_lib.sh sets --served-model-name)
    tokenizer: Optional[str]
    base_url: Optional[str]
    api_key: str


# The job script exports MOT_<ALIAS>_URL after it starts each server on a free port.
_LOCAL = {
    "drtulu": ("rl-research/DR-Tulu-8B", "Qwen/Qwen3-8B", 30001),
    "qwen3": ("Qwen/Qwen3-8B", "Qwen/Qwen3-8B", 30002),
    "qwen3_4b": ("Qwen/Qwen3-4B", "Qwen/Qwen3-4B", 30003),  # H5 (stretch)
}


def resolve(alias: str) -> Endpoint:
    """'drtulu' or 'qwen3' for the local vLLM servers; 'openai:<model>' for debugging without GPUs."""
    if alias.startswith("openai:"):
        return Endpoint(alias.split(":", 1)[1], None, None, os.environ.get("OPENAI_API_KEY", ""))
    if alias not in _LOCAL:
        raise KeyError(f"Unknown model alias {alias!r}; expected one of {sorted(_LOCAL)} or openai:<model>")
    model, tokenizer, port = _LOCAL[alias]
    url = os.environ.get(f"MOT_{alias.upper()}_URL", f"http://localhost:{port}/v1")
    return Endpoint(model, tokenizer, url, "dummy-key")


@lru_cache(maxsize=None)
def client(alias: str) -> LLMToolClient:
    """One base client per alias (each loads a tokenizer). Agents given tools copy it."""
    e = resolve(alias)
    return LLMToolClient(model_name=e.model, tokenizer_name=e.tokenizer, base_url=e.base_url, api_key=e.api_key)


def mcp_port() -> int:
    """Port of the dr_agent MCP tool server started by the job script."""
    return int(os.environ.get("MOT_MCP_PORT", 8000))
