from contextlib import contextmanager
from types import SimpleNamespace

import pandas as pd

from experiments.deepscholar_baseline.postfilter_hop import filter_expand_rank


class Config(SimpleNamespace):
    def model_copy(self, *, update):
        return Config(**(vars(self) | update))


def frame(*names):
    return pd.DataFrame([
        {"url": f"https://arxiv.org/abs/{name}", "title": name,
         "snippet": "target method", "date": "2020-01-01", "context": name}
        for name in names
    ])


def test_hop_uses_only_passing_seed_and_ranks_only_passing_neighbors():
    cfg = Config(use_sem_filter=True, use_sem_topk=True, sem_topk_kwargs={})
    seed, rejected, neighbor, irrelevant = ("2001.00001", "2001.00002",
                                             "2001.00003", "2001.00004")
    calls, stages, audit = [], [], []

    def native_filter(config, docs, topic):
        calls.append((config.use_sem_filter, config.use_sem_topk, docs["title"].tolist()))
        assert topic == "target method"
        return docs[~docs["title"].isin([rejected, irrelevant])]

    def hop(url, *, K, select):
        assert url.endswith(seed)
        assert K == 16
        assert list(select([{}, {}])) == [0, 1]
        return frame(neighbor, irrelevant).rename(
            columns={"url": "link", "snippet": "abstract", "date": "published"})

    @contextmanager
    def measure(name):
        stages.append(name)
        yield

    ranked = filter_expand_rank(native_filter, cfg, frame(seed, rejected), "target method",
                                SimpleNamespace(citation_hop=hop), audit, measure)
    assert calls == [(True, False, [seed, rejected]), (True, False, [neighbor, irrelevant]),
                     (False, True, [seed, neighbor])]
    assert stages == ["initial_relevance", "hop_discovery", "hop_relevance", "final_ranking"]
    assert ranked["title"].tolist() == [seed, neighbor]
    assert audit[0]["ranked_neighbor_urls"] == [f"https://arxiv.org/abs/{neighbor}"]
    assert cfg.use_sem_filter and cfg.use_sem_topk


def test_no_passing_seed_does_not_hop():
    cfg = Config(use_sem_filter=True, use_sem_topk=True, sem_topk_kwargs={})
    audit = []
    result = filter_expand_rank(lambda _c, d, _t: d.iloc[:0], cfg, frame("2001.00001"),
                                "target", object(), audit)
    assert result.empty
    assert audit[0]["skipped"] == "no_relevant_seed"
