"""Benchmark adapters: load items, export outputs to the official format, run the official scorer."""

from .base import Benchmark, Item


def get(name: str) -> Benchmark:
    if name in ("researchqa", "researchqa_dev"):
        from .researchqa import ResearchQA

        return ResearchQA("dev" if name == "researchqa_dev" else "test_mini")
    if name == "deepscholar":
        from .deepscholar import DeepScholar

        return DeepScholar()
    if name == "drb2":
        from .drb2 import DeepResearchBench2

        return DeepResearchBench2()
    raise KeyError(f"Unknown benchmark {name!r}; expected one of {NAMES}")


NAMES = ("researchqa", "researchqa_dev", "deepscholar", "drb2")
