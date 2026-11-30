import io

import httpx
import pytest
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject

from experiments.deepscholar_baseline.budget import GuardError, MatchedLedger, MatchedLimits
from experiments.deepscholar_baseline.integration import Request
from experiments.deepscholar_baseline.retrieval import Retrieval


def pdf_bytes(title="Fixture paper"):
    writer = PdfWriter()
    page = writer.add_blank_page(width=600, height=800)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)}),
    })
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 50 700 Td (Results: measured cooling gain is 18 percent.) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    writer.add_metadata({"/Title": title})
    target = io.BytesIO()
    writer.write(target)
    return target.getvalue()


def adapter(transport, **kwargs):
    retrieval = Retrieval(
        Request("fixture", "researchqa", "OPAQUE", **kwargs), MatchedLedger(MatchedLimits()),
        client=httpx.Client(transport=httpx.MockTransport(transport)),
    )
    retrieval._admit(dict(url="https://arxiv.org/abs/2001.00001v1",
                         title="Fixture paper", snippet="Original abstract.", date="2020-01-01"))
    return retrieval


def test_pdf_fallback_extracts_real_source_text_without_mutating_abstract():
    calls = []
    def transport(request):
        calls.append(request)
        if "/html/" in request.url.path:
            return httpx.Response(404)
        assert request.url.path == "/pdf/2001.00001v1"
        return httpx.Response(200, content=pdf_bytes(), headers={"content-type": "application/pdf"})
    retrieval = adapter(transport)
    retrieval.read_fulltext("https://arxiv.org/abs/2001.00001v1")
    assert "measured cooling gain is 18 percent" in retrieval.fulltext["arxiv.org/abs/2001.00001"]
    assert retrieval.sources["arxiv.org/abs/2001.00001"]["snippet"] == "Original abstract."
    assert retrieval.ledger.acquisition_queries == 1 and retrieval.ledger.retrieval_calls == 2
    assert retrieval.audit[-1]["format"] == "pdf"
    assert retrieval.audit[-1]["excerpt_chars"] <= 12000
    assert len(calls) == 2


def test_pdf_title_exclusion_is_enforced():
    retrieval = adapter(
        lambda r: httpx.Response(404) if "/html/" in r.url.path else
        httpx.Response(200, content=pdf_bytes("Forbidden research article")),
        blocked_titles=("Forbidden research article",),
    )
    with pytest.raises(GuardError, match="Blocked PDF title"):
        retrieval.read_fulltext("https://arxiv.org/abs/2001.00001v1")
    assert not retrieval.fulltext


def test_fulltext_redirect_and_download_bounds():
    retrieval = adapter(lambda r: httpx.Response(302, headers={"location": "https://evil.example/paper"}))
    with pytest.raises(GuardError, match="Blocked full-text target"):
        retrieval.read_fulltext("https://arxiv.org/abs/2001.00001v1")
    assert retrieval.ledger.retrieval_calls == 1
    retrieval = adapter(lambda r: httpx.Response(200, content=b"123456"))
    with pytest.raises(GuardError, match="download limit"):
        retrieval._paper_get("https://arxiv.org/pdf/2001.00001v1", 5)
