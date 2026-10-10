"""Systems a run can evaluate. Each is built from a YAML config in configs/systems/."""

from typing import Any, Dict


def build(config: Dict[str, Any], tool_mode: str):
    """tool_mode comes from the benchmark ("default" or "arxiv")."""
    kind = config.get("type")
    if kind == "single_agent":
        from .single import SingleAgentSystem

        return SingleAgentSystem(config, tool_mode)
    if kind == "mixture_of_tools":
        from .harness import MixtureOfToolsSystem

        return MixtureOfToolsSystem(config, tool_mode)
    raise ValueError(f"Unknown system type {kind!r}")
