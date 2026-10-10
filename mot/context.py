"""Per-query state that tools read at call time.

Tools are built once per run and shared by every query, so anything that differs per query
(the task's tool policy, the tool-call budget, the trace, the snippet registry) lives in a
context variable set by the runner around each query. asyncio tasks inherit a copy of the
context when they are created, and the objects inside are mutable, so nested calls (a
specialist inside the orchestrator, parallel page fetches) all update the same state.
"""

import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

from .policy import OPEN, ToolPolicy


class Budget:
    """Counts leaf tool calls (search and browse). total=None means unlimited."""

    def __init__(self, total: Optional[int]):
        self.total = total
        self.used = 0

    def try_spend(self) -> bool:
        # No await between the check and the increment, so this is atomic under asyncio.
        if self.total is not None and self.used >= self.total:
            return False
        self.used += 1
        return True

    @property
    def remaining(self) -> Optional[int]:
        return None if self.total is None else self.total - self.used


class Tracer:
    """Collects one query's events; the runner writes them as one line of traces.jsonl."""

    def __init__(self) -> None:
        self.t0 = time.time()
        self.events: List[Dict[str, Any]] = []

    def log(self, kind: str, **fields: Any) -> None:
        self.events.append(
            {"t": round(time.time() - self.t0, 3), "kind": kind, "agent": current_agent(), **fields}
        )


class SourceRegistry:
    """Every snippet or page shown to any agent in this query, by the id the model cites.

    dr_agent formats search results as <snippet id={call_id}-{index}>, so the same key
    resolves a <cite id="..."> in the final answer back to its title and URL.
    """

    def __init__(self) -> None:
        self.by_id: Dict[str, Dict[str, Any]] = {}

    def add(self, source_id: str, *, title: str, url: str, text: str, tool: str) -> None:
        self.by_id[source_id] = {"title": title, "url": url, "text": text, "tool": tool}

    def get(self, source_id: str) -> Optional[Dict[str, Any]]:
        return self.by_id.get(source_id.strip())


@dataclass
class QueryState:
    query_id: str
    problem: str = ""  # the benchmark question; the page reader cleans pages against it
    policy: ToolPolicy = OPEN
    # "shared": one budget for every agent. "per_agent": each agent role gets its own.
    budget_total: Optional[int] = None
    budget_mode: str = "shared"
    tracer: Tracer = field(default_factory=Tracer)
    sources: SourceRegistry = field(default_factory=SourceRegistry)
    # Delegations already answered in this query, keyed by (role, normalized sub-question).
    answered: Dict[Any, str] = field(default_factory=dict)
    _budgets: Dict[str, Budget] = field(default_factory=dict)

    def budget(self, agent: Optional[str] = None) -> Budget:
        key = "shared" if self.budget_mode == "shared" else (agent or current_agent())
        if key not in self._budgets:
            self._budgets[key] = Budget(self.budget_total)
        return self._budgets[key]

    def tool_calls_used(self) -> int:
        return sum(b.used for b in self._budgets.values())


_state: ContextVar[Optional[QueryState]] = ContextVar("mot_query_state", default=None)
_agent: ContextVar[str] = ContextVar("mot_agent", default="agent")


def current() -> Optional[QueryState]:
    return _state.get()


def current_agent() -> str:
    return _agent.get()


@contextmanager
def query_scope(state: QueryState) -> Iterator[QueryState]:
    token = _state.set(state)
    try:
        yield state
    finally:
        _state.reset(token)


@contextmanager
def agent_scope(name: str) -> Iterator[None]:
    token = _agent.set(name)
    try:
        yield
    finally:
        _agent.reset(token)
