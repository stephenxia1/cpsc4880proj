"""Citation grounding: DeepScholar-bench Cite-P and claim coverage, against a loopback stub."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import threading

import pytest

from .grounding import clean_text, judge, parse_support, score_answer, sentences, support_prompt

SOURCES = [
    {"url": "https://arxiv.org/abs/2001.00001v2", "title": "Alpha", "snippet": "ALPHA_ABSTRACT"},
    {"url": "https://doi.org/10.1000/beta", "title": "Beta", "snippet": "BETA_ABSTRACT"},
    {"url": "https://arxiv.org/abs/2001.00003", "title": "Gamma", "snippet": "GAMMA_ABSTRACT"},
]
LONG = "x" * 60


def answer():
    return (
        "# Related work\n\n"
        f"Claim one about alpha and beta {LONG} [A](http://arxiv.org/pdf/2001.00001) and [B](https://doi.org/10.1000/beta). "
        f"Claim two cites nothing at all {LONG}. "
        f"Claim three per Smith et al. cites beta again {LONG} [B again](https://doi.org/10.1000/beta).\n\n"
        f"Claim four cites an unknown paper {LONG} [Z](https://example.org/z). Short one [A](https://arxiv.org/abs/2001.00001)."
    )


def test_citations_are_numbered_by_first_appearance_and_matched_by_normalized_url():
    text, docs, unmatched = clean_text(answer(), SOURCES)
    assert docs == [("Alpha", "ALPHA_ABSTRACT"), ("Beta", "BETA_ABSTRACT"), ("", "")]
    assert unmatched == 1
    assert "[1] and [2]" in text and "[2]." in text and "[3]." in text and "Short one [1]." in text


def test_sentences_keep_et_al_and_split_paragraphs():
    text, _, _ = clean_text(answer(), SOURCES)
    split = sentences(text)
    assert split[0] == "# Related work"
    assert any(s.startswith("Claim three per Smith et al. cites") for s in split)
    assert [s[:11] for s in split if s.startswith("Claim")] == ["Claim one a", "Claim two c", "Claim three",
                                                               "Claim four "]
    assert split[-1] == "Short one [1]."


def test_cite_p_and_claim_coverage_follow_the_upstream_definitions():
    # The judge says a source supports a claim only for Alpha, and for Beta on claim three.
    def support(premise, claim):
        return int("ALPHA_ABSTRACT" in premise or ("BETA_ABSTRACT" in premise and "three" in claim))

    m = score_answer(answer(), SOURCES, support)
    # Long sentences: one (Alpha yes, Beta no -> 0.5), two (uncited -> 0), three (Beta yes -> 1),
    # four (unknown -> 0). Heading and "Short one" are under 50 characters.
    assert m["sentences_scored"] == 4 and m["claims_scored"] == 4
    assert m["cite_p_percent"] == pytest.approx(100 * (0.5 + 0 + 1 + 0) / 4)
    # Claim coverage: one (Alpha+Beta together contain Alpha -> 1), two 0, three 1, four 0.
    assert m["claim_coverage_percent"] == pytest.approx(50.0)
    assert m["precision_among_cited_percent"] == pytest.approx(100 * (0.5 + 1 + 0) / 3)
    assert m["cited_sentence_percent"] == pytest.approx(75.0)
    assert (m["citation_pairs"], m["supported_pairs"], m["cited_sources"], m["unmatched_links"]) == (4, 2, 3, 1)


def test_an_answer_without_citations_scores_zero():
    m = score_answer(f"An uncited claim that is long enough {LONG}. Another one {LONG}.", SOURCES,
                     lambda premise, claim: 1)
    assert (m["cite_p_percent"], m["claim_coverage_percent"], m["cited_sentence_percent"]) == (0, 0, 0)
    assert m["precision_among_cited_percent"] is None


def test_upstream_rendered_citations_are_parsed_and_stripped():
    # deepscholar_base/utils/summary_generation.py renders [n] as \[[<id>' <date>](<url>)\].
    text = (f"Ablation removes neurons to measure their effect {LONG} "
            "\\[[2001.00001' 2020-01-01](https://arxiv.org/abs/2001.00001)\\]"
            "\\[[10.1000/beta](https://doi.org/10.1000/beta)\\].")
    seen = []
    m = score_answer(text, SOURCES, lambda premise, claim: seen.append((premise, claim)) or 1)
    assert m["citation_pairs"] == 2 and m["cited_sources"] == 2 and m["unmatched_links"] == 0
    assert all(claim == f"Ablation removes neurons to measure their effect {LONG}." for _, claim in seen)
    assert m["cite_p_percent"] == 100 and m["claim_coverage_percent"] == 100


@pytest.mark.parametrize("raw,expected", [("1", (1, True)), (" 0.", (0, True)), ("1\n", (1, True)),
                                          ("Yes", (0, False)), ("10", (0, False)), ("<think>x</think>1", (1, True))])
def test_replies_parse_like_upstream(raw, expected):
    assert parse_support(raw) == expected


def test_prompt_is_upstream_verbatim():
    prompt = support_prompt("Title: T\nA", "C")
    assert prompt.startswith("You are an Attribution Validator. Your task is to verify whether a given reference "
                             "can support the given claim.\n\nClaim: C\nReference: Title: T\nA\n\n")
    assert prompt.endswith("Do not explain your answer, just return '1' or '0'.\nAnswer:")


class Stub(BaseHTTPRequestHandler):
    calls = []

    def log_message(self, *args):
        pass

    def _send(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send({"object": "list", "data": [{"id": "stub/judge", "object": "model"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        Stub.calls.append(body)
        prompt = body["messages"][-1]["content"]
        reply = "1" if "ALPHA_ABSTRACT" in prompt else "0"
        self._send({"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": reply}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}})


def test_judge_scores_every_arm_in_a_root(tmp_path):
    root = tmp_path / "root"
    status = {"original_id": "q", "arm_order": [], "arms": {}}
    for arm, text in (("mot_hop_d1_r1", answer()), ("mot_search1_r1", f"Uncited {LONG}.")):
        (root / arm).mkdir(parents=True)
        row = {"example_id": "e", "final_response": text, "original_data": {"orig_id": "q"},
               "sources": {str(i): s for i, s in enumerate(SOURCES)}}
        (root / arm / "outputs.jsonl").write_text(json.dumps(row) + "\n")
        status["arm_order"].append(arm)
        status["arms"][arm] = {"answer_sha256": hashlib.sha256(text.encode()).hexdigest()}
    (root / "quality-status.json").write_text(json.dumps(status))
    server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Stub.calls.clear()
    try:
        judge(root, f"http://127.0.0.1:{server.server_port}/v1", tmp_path / "out", model_name="stub/judge")
    finally:
        server.shutdown()
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["status"] == "completed" and summary["unparsed_replies"] == 0
    assert summary["arms"]["mot_search1_r1"]["claim_coverage_percent"] == 0
    hop = summary["arms"]["mot_hop_d1_r1"]
    assert hop["cite_p_percent"] == pytest.approx(100 * 0.5 / 4) and hop["claim_coverage_percent"] == 25.0
    # Identical prompts are judged once: claim one needs Alpha, Beta and Alpha+Beta; claims three
    # and four each need one document, which claim coverage then reuses from the cache.
    assert summary["model_calls"] == len(Stub.calls) == 5
    assert all(c["temperature"] == 0 and c["max_tokens"] == 8 for c in Stub.calls)
    assert summary["protocol"]["arms"] == ["mot_hop_d1_r1", "mot_search1_r1"]
    with pytest.raises(ValueError, match="changed"):
        (root / "mot_search1_r1" / "outputs.jsonl").write_text(json.dumps(
            {"final_response": "tampered", "sources": {}, "original_data": {"orig_id": "q"}}) + "\n")
        judge(root, "http://127.0.0.1:1/v1", tmp_path / "out2", model_name="stub/judge")
