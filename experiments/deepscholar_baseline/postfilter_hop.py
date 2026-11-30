"""Add one bounded citation hop between native relevance filtering and ranking."""
from contextlib import nullcontext
from types import SimpleNamespace

import pandas as pd

from mot.policy import normalize_url
from .comparison import _format_frame
from .planner_tools import source_catalog


ARM = "postfilter_hop"
NEIGHBOR_LIMIT = 16


def filter_expand_rank(native_filter, configs, docs, topic, retrieval, audit, measure=None):
    """Use the native predicates and ranker, with no full-text or writer changes."""
    if not (configs.use_sem_filter and configs.use_sem_topk):
        raise ValueError("Post-filter hop requires both native filter stages")
    measure = measure or (lambda _: nullcontext())
    relevance = configs.model_copy(update={"use_sem_topk": False})
    ranking = configs.model_copy(update={"use_sem_filter": False,
                                         "sem_topk_kwargs": dict(configs.sem_topk_kwargs)})
    with measure("initial_relevance"):
        passed = native_filter(relevance, docs, topic)
    event = {"executed_tool": ARM, "initial_candidates": len(docs),
             "initial_passed": len(passed), "neighbor_limit": NEIGHBOR_LIMIT,
             "added_urls": [], "passing_neighbor_urls": [], "ranked_neighbor_urls": []}
    audit.append(event)
    if passed.empty:
        event["skipped"] = "no_relevant_seed"
        return passed
    passed_rows = {normalize_url(row["url"]): row for row in passed.to_dict(orient="records")}
    catalog = source_catalog(SimpleNamespace(sources=passed_rows, fulltext={}), topic)
    if catalog:
        seed = next(iter(catalog.values()))["url"]
    else:
        # All these rows have passed the native relevance check; ties use pool order.
        seed = passed.iloc[0]["url"]
    event["seed_url"] = seed
    # The adapter's selection hook screens out already admitted papers before
    # modifying the pool. Relevance itself is decided by the native predicate.
    with measure("hop_discovery"):
        neighbors = _format_frame(retrieval.citation_hop(
            seed, K=NEIGHBOR_LIMIT, select=lambda rows: range(len(rows))))
    event["added_urls"] = neighbors["url"].tolist()
    if not neighbors.empty:
        neighbors["query"] = ARM
        with measure("hop_relevance"):
            neighbors = native_filter(relevance, neighbors, topic)
        event["passing_neighbor_urls"] = neighbors["url"].tolist()
    combined = pd.concat([passed, neighbors], ignore_index=True) if not neighbors.empty else passed
    with measure("final_ranking"):
        ranked = native_filter(ranking, combined, topic)
    added = {normalize_url(u) for u in event["passing_neighbor_urls"]}
    event["ranked_neighbor_urls"] = [u for u in ranked["url"] if normalize_url(u) in added]
    return ranked
