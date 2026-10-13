"""The citation check, shared by the harness and the single-agent baseline so neither gets a
cleanup the other lacks.

An answer that cites ids no tool retrieved in this query (or cites nothing although tools
returned evidence) gets one revision turn naming the problem; ids still unknown afterwards
are dropped, keeping their text.
"""

from typing import Any, Dict, Tuple

from . import context
from .citations import drop_unknown_cites, extract_answer, parse_cites

REVISION_NUDGE = (
    "Your answer {problem}. Rewrite the complete answer, keeping its content, and cite only snippet ids "
    'that appear in the evidence above, with <cite id="..."> tags. Leave out any claim no evidence item supports.'
)


def unknown_cite_ids(answer: str, sources: "context.SourceRegistry"):
    """Cited ids that no tool retrieved in this query, in order, without repeats."""
    ids = [i for cited, _ in parse_cites(answer) for i in cited]
    return list(dict.fromkeys(i for i in ids if not sources.get(i)))


async def check_citations(
    reviser, question: str, history: str, final: str, state: "context.QueryState", gen: Dict[str, Any]
) -> Tuple[str, Dict[str, Any]]:
    """(answer, fields for the output record). `reviser` is a FinalAnswerAgent holding the
    answering agent's system prompt; `history` is that agent's transcript up to its answer."""
    bad = unknown_cite_ids(final, state.sources)
    uncited = not parse_cites(final) and bool(state.sources.by_id)
    info: Dict[str, Any] = {"unknown_ids_first_answer": len(bad), "uncited_first_answer": uncited}
    if bad or uncited:
        problem = f"cites ids that are not in the evidence: {', '.join(bad[:20])}" if bad else "cites none of the evidence"
        revised = await reviser(
            question=question, history=history, nudge=REVISION_NUDGE.format(problem=problem),
            generation_prefix="<answer>", **gen,
        )
        final = extract_answer(revised.generated_text)
        info["citation_revision_text"] = revised.generated_text
    final, dropped = drop_unknown_cites(final, state.sources.get)
    info["unknown_ids_dropped"] = dropped
    state.tracer.log(
        "citation_check", revised=bool(bad or uncited),
        **{k: v for k, v in info.items() if k != "citation_revision_text"},
    )
    return final, info
