"""Process-wide setup. Import this before anything from dr_agent."""

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY = Path(os.environ.get("MOT_THIRD_PARTY", REPO_ROOT / "third_party"))
DR_TULU_AGENT_DIR = THIRD_PARTY / "dr-tulu" / "agent"
DEEPSCHOLAR_DIR = THIRD_PARTY / "deepscholar-bench"
DRB2_DIR = THIRD_PARTY / "DeepResearch-Bench-II"

load_dotenv(REPO_ROOT / ".env")

# dr_agent wraps every generate_with_tools call in one class-level semaphore (default 20).
# The browse reader runs inside the search agent's call, and our specialists run inside the
# orchestrator's call, so once every slot holds an outer call the inner calls wait until the
# AgentAsTool timeout (60 s) fires and the tool silently fails. The runner bounds concurrency
# per query instead, so this limit only has to be large.
os.environ.setdefault("LLM_MAX_CONCURRENT_CALLS", "100000")

# The MCP client shares the same pattern; keep it in line with the runner's concurrency.
os.environ.setdefault("MCP_MAX_CONCURRENT_CALLS", "64")

# MCP_ERROR_HANDLING_MODE stays at dr_agent's default ("raise_except_timeout"): only in that
# mode does its MCP client retry transient failures. The exception it raises after its last
# retry is caught in PolicyTool and handed to the agent as a tool error, so a failed Jina
# fetch or Semantic Scholar 429 does not end the query.

# Per-request messages from LiteLLM drown the job logs.
os.environ.setdefault("LITELLM_LOG", "ERROR")


def cache_dir() -> Path:
    """Root for every on-disk cache this project writes (MCP API cache, arXiv cache)."""
    path = Path(os.environ.get("MOT_CACHE_DIR", REPO_ROOT / ".cache"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def judge_suffix() -> str:
    """File-name suffix for scores: '' for the official judge, '_local' for the open-model dev
    judge (MOT_JUDGE_BASE_URL), '_local_<tag>' when MOT_JUDGE_TAG names a second dev judge so
    its scores sit beside the first judge's instead of replacing them."""
    if not os.environ.get("MOT_JUDGE_BASE_URL"):
        return ""
    tag = os.environ.get("MOT_JUDGE_TAG", "").strip()
    return f"_local_{tag}" if tag else "_local"
