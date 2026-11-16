"""Versioned source overlay: raw upstream stays untouched, edits fail closed."""

import hashlib
import json
import re
import shutil
from pathlib import Path

from .integration import verify_upstream

VERSION = "deepscholar-compat-v2"

MERGE_OLD = '''        if self.papers_df is None or len(self.papers_df) == 0:
            self.papers_df = new.copy()
        url_map = {row["url"]: row for row in self.papers_df.to_dict(orient="records")}
        info = new.to_dict(orient="records")
        info = [{**url_map[row["url"]], **row} for row in info if row["url"] in url_map]
        merged = pd.concat([self.papers_df, pd.DataFrame(info)], ignore_index=True)
        self.papers_df = merged.drop_duplicates(subset=["url"])'''

MERGE_NEW = '''        if new is None or new.empty:
            return
        old = [] if self.papers_df is None else self.papers_df.to_dict(orient="records")
        by_url = {row["url"]: dict(row) for row in old}
        for row in new.to_dict(orient="records"):
            previous = by_url.get(row["url"], {})
            by_url[row["url"]] = {
                **previous,
                **{key: value for key, value in row.items()
                   if value is not None and (not isinstance(value, str) or value != "")},
            }
        self.papers_df = pd.DataFrame(list(by_url.values()))'''

RECURSIVE_NEW = '''async def recursive_search(
    configs: Configs,
    topic: str,
    end_date: datetime | None = None,
) -> tuple[list[str], pd.DataFrame, str]:
    # compat-v1: retain every round's candidates and queries; preserve stages.
    results = pd.DataFrame(columns=["title", "url", "snippet", "query", "context", "date"])
    queries = []
    background = ""
    for i in range(configs.num_search_steps):
        configs.logger.info(f"Running search step {i+1} of {configs.num_search_steps}")
        round_frames = []
        try:
            round_queries, round_results = await _multiquery_search(
                arxiv_multiquery_system_prompt, topic, background,
                [WebSearchCorpus.ARXIV], configs, end_date,
            )
            queries.extend(round_queries)
            if round_results is not None:
                round_frames.append(round_results)
        except Exception as e:
            configs.logger.error(f"Error searching for arxiv: {e}")
        if configs.enable_web_search:
            web_queries, web_results = await _multiquery_search(
                web_multiquery_system_prompt, topic, background,
                configs.web_corpuses, configs, end_date,
            )
            queries.extend(web_queries)
            if web_results is not None:
                round_frames.append(web_results)
        frames = [frame for frame in [results, *round_frames] if not frame.empty]
        if not frames:
            continue
        results = pd.concat(frames, ignore_index=True).fillna("").drop_duplicates(subset=["url"])
        background = await generate_section_summary(
            topic, results, background_summarization_instructions, background,
            lm=configs.search_lm,
        )
    return queries, results, background


'''


def _replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Overlay source anchor changed; refuse an ambiguous patch")
    return source.replace(old, new, 1)


def transformed_sources(upstream: Path):
    verify_upstream(upstream)
    package = upstream / "deepscholar_base"
    sources = {str(p.relative_to(package)): p.read_text() for p in package.rglob("*.py")}
    agent = sources["search/agentic_search.py"]
    agent = _replace_once(agent, MERGE_OLD, MERGE_NEW)
    # Propagate latched provider errors through every native search/read catch.
    # Never turn provider unavailability into a model-correctable tool result.
    agent = "from experiments.deepscholar_baseline.budget import ProviderUnavailable\n" + agent
    agent, count = re.subn(
        r"(?m)^([ ]*)except Exception as e:\n",
        r"\1except ProviderUnavailable:\n\1    raise\n\1except Exception as e:\n", agent,
    )
    if count != 3:
        raise ValueError("Unexpected upstream search/read exception paths")
    for expression in ("len(ctx.context.papers_df)",):
        agent = agent.replace(expression, "(0 if ctx.context.papers_df is None else len(ctx.context.papers_df))")
    agent = _replace_once(
        agent, 'base_url=lm.kwargs.get("api_base"),',
        'base_url=lm.kwargs.get("api_base"),\n'
        '        api_key=lm.kwargs["api_key"],\n        max_retries=0,',
    )
    # Both model constructors use this exact expression.
    if agent.count("model=lm.model,") != 2:
        raise ValueError("Unexpected SDK model bridge")
    agent = agent.replace('model=lm.model,', 'model=lm.model.removeprefix("openai/"),')
    agent = _replace_once(
        agent, "model_configs = ModelSettings(\n",
        "model_configs = ModelSettings(\n        max_tokens=lm.max_tokens,\n",
    )
    agent = _replace_once(agent, "max_turns=100,", 'max_turns=getattr(configs, "agent_max_turns", 100),')
    sources["search/agentic_search.py"] = agent
    recursive = sources["search/recursive_search.py"]
    start, end = recursive.index("async def recursive_search("), recursive.index("########### Search ###########")
    sources["search/recursive_search.py"] = recursive[:start] + RECURSIVE_NEW + recursive[end:]
    # Avoid mutating the root LM's kwargs and preserve max_tokens on implicit
    # stage derivation as well. The integration still passes explicit stage LMs.
    config = sources["configs.py"]
    config = _replace_once(config, "configured_lm_kwargs = configured_lm.kwargs",
                           "configured_lm_kwargs = dict(configured_lm.kwargs)")
    config = _replace_once(config, 'configured_lm_kwargs.pop("max_completion_tokens")',
                           'configured_lm_kwargs.pop("max_completion_tokens", None)')
    config = _replace_once(config, "model=configured_lm.model,\n",
                           "model=configured_lm.model,\n                    max_tokens=configured_lm.max_tokens,\n")
    sources["configs.py"] = config
    for name, source in sources.items():
        compile(source, name, "exec")
    return sources


def materialize(upstream: Path, cache: Path):
    sources = transformed_sources(upstream)
    manifest = {
        "version": VERSION,
        "raw_upstream": verify_upstream(upstream),
        "overlay_sha256": {
            name: hashlib.sha256(source.encode()).hexdigest() for name, source in sorted(sources.items())
        },
    }
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    dest = cache / digest
    if dest.exists():
        if json.loads((dest / "manifest.json").read_text()) != manifest:
            raise ValueError("Existing overlay manifest differs")
        for name, source in sources.items():
            if (dest / "deepscholar_base" / name).read_text() != source:
                raise ValueError("Existing overlay source was modified")
        return dest, manifest
    # An interrupted preparation leaves an incomplete directory, never silently
    # reused/overwritten. No original checkout is edited.
    dest.mkdir(parents=True)
    for name, source in sources.items():
        path = dest / "deepscholar_base" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return dest, manifest
