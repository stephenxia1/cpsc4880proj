"""Bounded PDF extraction worker; consumes PDF bytes on stdin, returns JSON."""
import io
import json
import re
import sys

from pypdf import PdfReader

MAX_PDF_BYTES = 20 * 1024 * 1024
MAX_EXCERPT_CHARS = 12000


def extract(content):
    """Read at most 24 pages and favor result/comparison passages in a bounded excerpt."""
    reader = PdfReader(io.BytesIO(content), strict=False)
    if reader.is_encrypted:
        raise ValueError("Encrypted PDF unsupported")
    chunks = []
    for index, page in enumerate(reader.pages[:24]):
        text = page.extract_text()[:24000]
        for offset in range(0, len(text), 1800):
            passage = text[offset:offset + 1800]
            score = sum(weight * bool(re.search(term, passage, re.I)) for term, weight in (
                (r"\bresults?\b", 4), (r"\bcompar", 3), (r"\blimitations?\b", 3),
                (r"\bconclusions?\b", 2), (r"\bexperiment", 1), (r"\bmethods?\b", 1),
            ))
            chunks.append((score, index, offset, f"[PDF page {index + 1}] {passage}"))
    selected, size = [], 0
    for _, page, offset, text in sorted(chunks, key=lambda c: (-c[0], c[1], c[2])):
        selected.append((page, offset, text))
        size += len(text)
        if size >= MAX_EXCERPT_CHARS:
            break
    text = "\n".join(c[2] for c in sorted(selected))[:MAX_EXCERPT_CHARS]
    return {"title": str((reader.metadata or {}).get("/Title", "")), "text": text}


def main():
    """Apply Unix memory/CPU limits before parsing untrusted PDF data."""
    import resource
    if sys.platform == "linux":
        resource.setrlimit(resource.RLIMIT_AS, (1024 ** 3, 1024 ** 3))
    resource.setrlimit(resource.RLIMIT_CPU, (20, 20))
    content = sys.stdin.buffer.read(MAX_PDF_BYTES + 1)
    if len(content) > MAX_PDF_BYTES or not content.startswith(b"%PDF-"):
        raise ValueError("Invalid or oversized PDF")
    print(json.dumps(extract(content)))


if __name__ == "__main__":
    main()
