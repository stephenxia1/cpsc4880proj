# Citation-graph hopping: implementation correction

The original v4 `citation_hop` was a keyword-search placeholder, not graph traversal.
The already-submitted v4 jobs use that frozen code; they cannot establish a
citation-graph benefit. This correction does not update their releases or submit jobs.

## Implemented behavior

- Accept only an admitted, policy-allowed arXiv seed.
- Resolve its arXiv DOI in OpenAlex, then fetch references and citing papers.
- Request at most 30 edge records total (15 per direction by default), without pagination.
- Keep valid arXiv IDs, deduplicate neighbors, exclude the seed and blocked sources.
- Fetch neighbor metadata and abstracts in one arXiv `id_list` request, not a keyword query.
- Apply the existing title, URL, and strict publication-cutoff admission checks.
- Return the normal source dataframe and retain edge-direction provenance in the audit.
- Skip extraction on empty tool results; never substitute an unrelated keyword search.

One hop consumes one shared acquisition action. Every physical HTTP request is
separately charged; a default hop makes up to three graph requests plus one metadata
request. OpenAlex requests are paced three seconds apart per adapter and successful
responses are cached for that adapter. Rate limits allow at most three attempts,
respecting `Retry-After` up to 60 seconds; longer cooldowns stop immediately.
Missing seeds return no evidence; authentication, rate-limit, and server errors
remain terminal under the existing fail-closed policy.

## Limits and evaluation

No new provider credentials or dependencies are required. Public OpenAlex
access can still be rate-limited. Graph ordering is provider-defined, not a
relevance or citation-count ranking; arXiv-only admission omits many journal papers.
Current graph edges are not a historical graph snapshot. Hydration checks original
publication dates, not whether the returned abstract version existed at the cutoff.
These temporal limitations must be disclosed for date-restricted evaluation.

Offline tests cover graph direction, ID hydration, duplicate and blocked-source
exclusion, cutoff enforcement, action/HTTP accounting, missing seeds, terminal
provider failures, and the routed pipeline. A new live release and run require
separate approval; existing frozen manifests intentionally no longer match this code.

For a fair tool-routing experiment, all arms must have the same available providers
and evidence access. The original abstract-only baselines remain useful access
ablations, but are not by themselves a matched-access test of adaptive routing.
