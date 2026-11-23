"""Citation grounding of saved answers: DeepScholar-bench's Cite-P and claim coverage.

Rubric coverage (phi4.py) asks whether an answer mentions what the rubric expects; it does
not check whether a cited source supports the sentence that cites it. This module scores
that, with the definitions and judge prompt of the pinned DeepScholar-bench evaluator
(third_party/deepscholar-bench @c95413b, eval/evaluator/cite_p.py, claim_coverage.py and
eval/prompts/support.py), applied to the answers in a judge root built by build_root.py:

- A citation is a Markdown link ``[text](url)`` in the answer. It is matched to the run's
  final sources by normalized URL; a link to anything else counts as a citation of an empty
  document (as upstream does for an arXiv id missing from paper.csv).
- Sentences shorter than 50 characters are skipped (upstream: the raw sentence for Cite-P,
  the sentence without citation markers for claim coverage).
- Cite-P: per sentence, the share of its citations whose source supports it (a sentence
  without citations scores 0), averaged over sentences.
- Claim coverage: the share of sentences supported by their citations taken together
  (window 0: upstream's window loop re-checks the same sentence, so its window has no effect).
- The judge answers upstream's Attribution Validator prompt with 1 or 0; anything else is 0.

Deviations, all recorded in the protocol: links to any URL (not only arXiv) are citations,
because wide-corpus answers cite DOIs; sentences are split by a regular expression that
protects "et al." like upstream instead of NLTK's Punkt model (not installed in the harness
environment); and two diagnostics are added (citation precision among cited sentences, and
the share of sentences with any citation).

    python -m experiments.deepscholar_quality.grounding judge --root <judge root> \
        --base http://127.0.0.1:<port>/v1 --output <dir> --model-name mistralai/Mistral-Small-24B-Instruct-2501
"""
import argparse
import hashlib
import json
import logging
from pathlib import Path
import re
from urllib.parse import urlsplit

from mot.policy import normalize_url

from .phi4 import REVISIONS, sha, write

SYSTEM_PROMPT = "You are an intelligent and fair evaluator."
MIN_SENTENCE_CHARS = 50
LINK = re.compile(r"\[([^\[\]]+?)\]\((https?://[^\)]+)\)")  # link text without brackets
MARKER = re.compile(r"\[\d+")
ABBREVIATIONS = ("et al.", "e.g.", "i.e.", "cf.", "vs.", "Fig.", "Eq.", "Sec.", "approx.", "resp.")


def support_prompt(premise, hypothesis):
    """eval/prompts/support.py, verbatim."""
    user_prompt = "You are an Attribution Validator. Your task is to verify whether a given reference can support the given claim.\n\n"
    user_prompt += f"Claim: {hypothesis}\n"
    user_prompt += f"Reference: {premise}\n\n"
    user_prompt += "Does the reference support the claim? Answer '1' if it supports the claim, or '0' if it does not.\n"
    user_prompt += "Do not explain your answer, just return '1' or '0'.\n"
    user_prompt += "Answer:"
    return user_prompt


def parse_support(raw):
    """Upstream: strip non-word characters; exactly '0' or '1', else 0. Returns (value, parsed)."""
    cleaned = re.sub(r"[^\w]", "", (raw or "").split("</think>")[-1])
    return (int(cleaned), True) if cleaned in ("0", "1") else (0, False)


def clean_text(answer, sources):
    """Replace each Markdown citation with [k]; docs[k-1] = (title, abstract).

    Mirrors parsers/deepscholar_base.py: numbers follow first appearance, one per distinct
    source. Returns (text, docs, unmatched link count)."""
    by_url = {}
    for source in sources:
        key = normalize_url(str(source.get("url", "")))
        if key and key not in by_url:
            by_url[key] = (str(source.get("title", "")).strip(), str(source.get("snippet", "")).strip())
    ids, docs, unmatched = {}, [], 0

    def repl(match):
        nonlocal unmatched
        key = normalize_url(match.group(2).rstrip(".,;"))
        if key not in ids:
            ids[key] = len(ids) + 1
            if key not in by_url:
                unmatched += 1
            docs.append(by_url.get(key, ("", "")))
        return f"[{ids[key]}]"

    return LINK.sub(repl, answer).strip(), docs, unmatched


def sentences(text):
    """Sentence split: paragraphs, then terminal punctuation, protecting common abbreviations."""
    out = []
    for paragraph in re.split(r"\n\s*\n|\n(?=#)|(?<=\n)(?=[-*] )", text):
        protected = paragraph.replace("\n", " ")
        for i, abbr in enumerate(ABBREVIATIONS):
            protected = protected.replace(abbr, f"ABBR{i}PLACEHOLDER")
        for piece in re.split(r"(?<=[.!?])\s+(?=[A-Z\[(\"'])", protected):
            for i, abbr in enumerate(ABBREVIATIONS):
                piece = piece.replace(f"ABBR{i}PLACEHOLDER", abbr)
            if piece.strip():
                out.append(piece.strip())
    return out


def remove_citations(text):
    # Upstream renders a citation as an escaped bracket around the link, \[[id](url)\]; the
    # empty \[\] left after removing [k] is dropped too.
    text = re.sub(r"\s*\[\d+\]", "", text).replace(" |", "")
    return re.sub(r"\s*(\\\[\\\])+", "", text).strip()


def format_document(doc):
    return f"Title: {doc[0]}\n{doc[1]}"


def score_answer(answer, sources, support):
    """Cite-P, claim coverage and diagnostics for one answer. support(premise, claim) -> 0/1."""
    text, docs, unmatched = clean_text(answer, sources)
    cite_p, claims, among_cited, pairs, supported_pairs, cited, long_sentences = [], [], [], 0, 0, 0, 0
    for sent in sentences(text):
        refs = [int(x[1:]) - 1 for x in MARKER.findall(sent)]
        refs = [r for r in refs if 0 <= r < len(docs)]
        target = remove_citations(sent)
        if len(sent) >= MIN_SENTENCE_CHARS:
            long_sentences += 1
            verdicts = [support(format_document(docs[r]), target) for r in refs]
            pairs += len(verdicts)
            supported_pairs += sum(verdicts)
            cite_p.append(sum(verdicts) / len(verdicts) if verdicts else 0)
            if verdicts:
                cited += 1
                among_cited.append(sum(verdicts) / len(verdicts))
        if len(target) >= MIN_SENTENCE_CHARS:
            premise = " ".join(format_document(docs[r]) for r in refs)
            claims.append(1 if refs and support(premise, target) else 0)
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
    return {
        "cite_p_percent": 100 * mean(cite_p),
        "claim_coverage_percent": 100 * mean(claims),
        "precision_among_cited_percent": 100 * mean(among_cited) if among_cited else None,
        "cited_sentence_percent": 100 * cited / long_sentences if long_sentences else 0.0,
        "sentences_scored": long_sentences, "claims_scored": len(claims),
        "citation_pairs": pairs, "supported_pairs": supported_pairs,
        "cited_sources": len(docs), "unmatched_links": unmatched,
    }


def answers(root):
    """Saved answers and their final sources from a judge root, checked against its status file."""
    status = json.loads((root / "quality-status.json").read_text())
    out = {}
    for arm in status["arm_order"]:
        rows = [json.loads(line) for line in (root / arm / "outputs.jsonl").read_text().splitlines()]
        if len(rows) != 1:
            raise ValueError("Unexpected scoring scope")
        answer = rows[0]["final_response"]
        if hashlib.sha256(answer.encode()).hexdigest() != status["arms"][arm]["answer_sha256"]:
            raise ValueError("Saved answer changed")
        sources = [rows[0]["sources"][k] for k in sorted(rows[0].get("sources", {}), key=int)]
        out[arm] = (answer, sources)
    return status, out


def protocol(root, model_name):
    status, saved = answers(root)
    return {
        "task": "citation grounding (DeepScholar-bench Cite-P and claim coverage)",
        "model": model_name, "revision": REVISIONS.get(model_name),
        "temperature": 0, "seed": 0, "max_output_tokens": 8,
        "upstream": "third_party/deepscholar-bench@c95413b eval/evaluator/{cite_p,claim_coverage}.py, eval/prompts/support.py",
        "prompt_sha256": hashlib.sha256((SYSTEM_PROMPT + support_prompt("{premise}", "{claim}")).encode()).hexdigest(),
        "parser_sha256": sha(Path(__file__)),
        "min_sentence_chars": MIN_SENTENCE_CHARS, "claim_window": 0,
        "deviations": ["citations are Markdown links to any URL, matched to final sources by normalized URL",
                       "regex sentence split (NLTK Punkt not installed)",
                       "the empty escaped brackets around upstream-rendered citations are removed from claims",
                       "diagnostics added: precision among cited sentences, cited-sentence share"],
        "original_id": status.get("original_id"), "arms": list(saved),
        "answer_sha256": {arm: status["arms"][arm]["answer_sha256"] for arm in saved},
        "metric": "citation support judged against title and abstract; not factual accuracy",
    }


def judge(root, base, output, *, model_name):
    import openai
    parsed = urlsplit(base)
    if parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or parsed.path != "/v1":
        raise ValueError("Judge must use an explicit loopback endpoint")
    _, saved = answers(root)
    client = openai.OpenAI(base_url=base, api_key="local", max_retries=2, timeout=120)
    if model_name not in {m.id for m in client.models.list().data}:
        raise ValueError("Unexpected served judge model")
    output.mkdir(parents=True, exist_ok=False)
    state = {"status": "running", "protocol": protocol(root, model_name), "arms": {},
             "model_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "unparsed_replies": 0}
    write(output / "summary.json", state)
    cache = {}
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if "Qwen" in model_name else None

    def support(premise, claim):
        prompt = support_prompt(premise, claim)
        if prompt in cache:
            return cache[prompt]
        response = client.chat.completions.create(
            model=model_name, temperature=0.0, seed=0, max_tokens=8, extra_body=extra,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}])
        text = response.choices[0].message.content or ""
        value, ok = parse_support(text)
        state["model_calls"] += 1
        state["unparsed_replies"] += 0 if ok else 1
        if response.usage:
            state["prompt_tokens"] += response.usage.prompt_tokens
            state["completion_tokens"] += response.usage.completion_tokens
        with (output / "grounding-trace.RESTRICTED.jsonl").open("a") as f:
            f.write(json.dumps({"arm": current, "prompt": prompt, "response": text, "value": value,
                                "parsed": ok}) + "\n")
        cache[prompt] = value
        return value

    current = None
    try:
        for current, (answer, sources) in saved.items():
            state["arms"][current] = score_answer(answer, sources, support)
            write(output / "summary.json", state)
        state["status"] = "completed"
    except Exception as exc:
        state["status"] = "failed"
        state["error_type"] = type(exc).__name__
        raise
    finally:
        write(output / "summary.json", state)
        client.close()
    print(json.dumps({k: v for k, v in state.items() if k != "protocol"}))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=["judge"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    args = parser.parse_args()
    logging.getLogger("httpx").setLevel(logging.WARNING)
    judge(args.root, args.base, args.output, model_name=args.model_name)


if __name__ == "__main__":
    main()
