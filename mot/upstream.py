"""Access to DR Tulu's workflow script, which ships as a file rather than an importable module."""

import importlib.util
import sys
from functools import lru_cache
from types import ModuleType

from .env import DR_TULU_AGENT_DIR


@lru_cache(maxsize=None)
def auto_search() -> ModuleType:
    """Load third_party/dr-tulu/agent/workflows/auto_search_sft.py.

    It defines the SearchAgent, AnswerAgent and WebPageReaderAgentV2 used in the paper's
    evaluation, and the AutoReasonSearchWorkflow that wires them together.
    """
    path = DR_TULU_AGENT_DIR / "workflows" / "auto_search_sft.py"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Run scripts/setup/fetch_third_party.sh first."
        )
    spec = importlib.util.spec_from_file_location("drtulu_auto_search_sft", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def default_config_path() -> str:
    """The YAML the paper's evaluation script passes to generate-dataset."""
    return str(DR_TULU_AGENT_DIR / "workflows" / "auto_search_sft.yaml")
