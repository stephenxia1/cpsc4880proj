"""Answers and citations in DR Tulu's tag format, and rendering them for each benchmark."""

import re
from typing import Callable, Dict, List, Optional, Tuple

# DR Tulu's prompt shows both <cite id="..."> and <cite ids="...">; accept either.
CITE = re.compile(r'<cite\s+ids?\s*=\s*"([^"]*)"\s*>(.*?)</cite>', re.S)
_THINK_OR_ORPHAN = re.compile(r"<think>.*?</think>|</?think>", re.S)


def extract_answer(text: str) -> str:
    """Same post-processing as DR Tulu's SearchAgent.postprocess_output."""
    out = text
    if "</think>" in out:
        out = "".join(out.split("</think>")[1:]).strip()
    if "<answer>" in out:
        out = out.split("<answer>")[1].split("</answer>")[0].strip()
    out = out.replace("\boxed{", "\\boxed{")  # "\b" is a backspace: repairs a mangled \boxed
    if "\\boxed{" in out:
        out = out.split("\\boxed{")[1].split("}")[0].strip()
    return out


def parse_cites(text: str) -> List[Tuple[List[str], str]]:
    """[(ids, cited text)] in order of appearance."""
    return [
        ([i.strip() for i in ids.split(",") if i.strip()], " ".join(span.split()))
        for ids, span in CITE.findall(text or "")
    ]


def render(
    text: str,
    lookup: Callable[[str], Optional[Dict]],
    marker: Callable[[int, Dict], str],
    key: Callable[[Dict], str] = lambda s: s.get("url") or s.get("title", ""),
) -> Tuple[str, List[Dict], Dict[str, int]]:
    """Replace each <cite> with its text plus one marker per distinct source.

    Sources are numbered in order of first citation and de-duplicated by key (URL by default).
    Unknown ids are dropped. Returns (text, numbered sources, counts).
    """
    numbered: Dict[str, Dict] = {}
    counts = {"cites": 0, "ids": 0, "unknown_ids": 0}

    def replace(match: re.Match) -> str:
        counts["cites"] += 1
        markers = []
        for sid in (i.strip() for i in match.group(1).split(",")):
            if not sid:
                continue
            counts["ids"] += 1
            source = lookup(sid)
            if not source:
                counts["unknown_ids"] += 1
                continue
            k = key(source)
            if k not in numbered:
                numbered[k] = {**source, "n": len(numbered) + 1}
            m = marker(numbered[k]["n"], numbered[k])
            if m not in markers:
                markers.append(m)
        return match.group(2).strip() + ("".join(" " + m if i == 0 else m for i, m in enumerate(markers)))

    body = CITE.sub(replace, text or "")
    body = _THINK_OR_ORPHAN.sub("", body).strip()
    return body, sorted(numbered.values(), key=lambda s: s["n"]), counts
