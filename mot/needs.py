"""Which local models a set of system configs needs: python -m mot.needs configs/systems/a.yaml ...

Prints one alias per line (e.g. drtulu, qwen3). Job scripts use it to decide which vLLM
servers to start.
"""

import sys
from typing import Any, Dict, Set

import yaml


def aliases(config: Dict[str, Any]) -> Set[str]:
    found = set()
    if "model" in config:
        found.add(config["model"])
    tools = config.get("tools", {})
    if tools.get("use_browse_agent", True):
        found.add(tools.get("browse_model", "qwen3"))
    if "orchestrator" in config:
        found.add(config["orchestrator"]["model"])
    for role in config.get("roles", {}).values():
        found.add(role["model"])
    return {a for a in found if not a.startswith("openai:")}


if __name__ == "__main__":
    needed = set()
    for path in sys.argv[1:]:
        with open(path, encoding="utf-8") as f:
            needed |= aliases(yaml.safe_load(f))
    for alias in sorted(needed):  # nothing at all when no local model is needed
        print(alias)
