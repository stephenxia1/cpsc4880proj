from mot.citations import extract_answer, parse_cites, render
from mot.policy import ToolPolicy, arxiv_id, normalize_url
from mot.tools import parse_arxiv_feed


def test_normalize_url():
    assert normalize_url("https://www.Example.com/a/?utm_source=x#frag") == "example.com/a"
    assert normalize_url("http://arxiv.org/pdf/2501.18177v2") == "arxiv.org/abs/2501.18177"
    assert normalize_url("arxiv.org/html/2501.18177v1") == "arxiv.org/abs/2501.18177"
    assert arxiv_id("https://arxiv.org/abs/hep-th/9901001v1") == "hep-th/9901001"


def test_policy_blocks_urls_titles_and_later_arxiv_ids():
    policy = ToolPolicy.build(
        blocked_urls=["https://blocked.example.org/source"],
        blocked_titles=["The Blocked Source Article"],
        allowed_hosts=["arxiv.org"],
        date_cutoff="2025-06-03",
    )
    assert policy.is_blocked("http://blocked.example.org/source?utm_source=x")
    assert policy.is_blocked("https://blocked.example.org/source/page2")
    assert not policy.is_blocked("https://blocked.example.org/sourcecode")
    assert policy.is_blocked("https://other.org", title="the blocked source article!")
    assert policy.may_browse("https://arxiv.org/abs/2505.00001")
    assert not policy.may_browse("https://arxiv.org/abs/2507.00001")  # a later month
    assert not policy.may_browse("https://example.com/page")  # host not allowed


def test_extract_answer_matches_dr_tulu_postprocessing():
    text = "<think>plan</think>stuff <answer>The answer is \\boxed{42}.</answer>"
    assert extract_answer(text) == "42"
    assert extract_answer("<answer>Long <cite id=\"a-0\">claim</cite></answer>") == 'Long <cite id="a-0">claim</cite>'


def test_render_numbers_sources_by_first_use_and_drops_unknown_ids():
    sources = {
        "aaaaaaaa-0": {"title": "A", "url": "https://a.org"},
        "bbbbbbbb-1": {"title": "B", "url": "https://b.org"},
        "cccccccc-2": {"title": "A again", "url": "https://a.org"},
    }
    text = 'X <cite id="bbbbbbbb-1,aaaaaaaa-0">first</cite>. Y <cite ids="cccccccc-2, zzzzzzzz-9">second</cite>.'
    body, refs, counts = render(text, sources.get, marker=lambda n, s: f"[{n}]")
    assert body == "X first [1][2]. Y second [2]."
    assert [r["title"] for r in refs] == ["B", "A"]
    assert counts == {"cites": 2, "ids": 4, "unknown_ids": 1}
    assert parse_cites(text)[1] == (["cccccccc-2", "zzzzzzzz-9"], "second")


def test_parse_arxiv_feed():
    feed = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2501.18177v1</id>
        <published>2025-01-30T03:00:00Z</published>
        <title>Investigating Tax
          Evasion</title>
        <summary>We simulate agents.</summary>
        <author><name>A. Author</name></author>
      </entry>
    </feed>"""
    [entry] = parse_arxiv_feed(feed)
    assert entry["url"] == "https://arxiv.org/abs/2501.18177"
    assert entry["title"] == "Investigating Tax Evasion"
    assert entry["published"].startswith("2025-01-30")


def test_bare_cite_markers_are_rendered_and_do_not_swallow_the_next_citation():
    from mot.citations import parse_cites, render

    sources = {"a-0": {"url": "https://arxiv.org/abs/1", "title": "A"}, "b-1": {"url": "https://arxiv.org/abs/2", "title": "B"}}
    # The v3 orchestrator wrote unclosed markers after its claims, mixed with normal citations.
    text = 'Prosody improves <cite id="a-0">. Noise hurts <cite id="b-1">at high ratios</cite>.'
    body, refs, counts = render(text, sources.get, marker=lambda n, s: f"[{n}]")
    assert body == "Prosody improves [1]. Noise hurts at high ratios [2]."
    assert [r["title"] for r in refs] == ["A", "B"] and counts["unknown_ids"] == 0
    assert parse_cites(text) == [(["a-0"], ""), (["b-1"], "at high ratios")]


def test_drop_unknown_cites_keeps_text_and_known_ids():
    from mot.citations import drop_unknown_cites

    known = {"a-0", "b-1"}.__contains__
    text = 'X <cite id="a-0,zz-9">one</cite>. Y <cite id="zz-1">two</cite>. Z <cite id="b-1">. W <cite id="qq-2">.'
    out, dropped = drop_unknown_cites(text, known)
    assert out == 'X <cite id="a-0">one</cite>. Y two. Z <cite id="b-1">. W .'
    assert dropped == 3
