"""Check that every quote in an answer really appears in the source it cites."""

import re
from dataclasses import dataclass

from rapidfuzz import fuzz

from policy_rag.generation.schema import Citation
from policy_rag.ingest.chunk import Chunk

MIN_SIMILARITY = 95  # out of 100; allows small slips (a missing comma), not rewording

# Characters that look different but mean the same in a quote.
SAME_CHARS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


@dataclass
class CheckedCitation:
    source: int
    doc_id: str | None
    page: int | None
    quote: str
    verified: bool


def normalize(text: str) -> str:
    return " ".join(text.translate(SAME_CHARS).lower().split())


def numbers_in(text: str) -> set[str]:
    # "Rs.9,000" -> {"9000"}. Commas are dropped so "90,000" and "90000" match.
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def quote_in_text(quote: str, text: str) -> bool:
    # Claude sometimes joins two parts of a sentence with "..."; each part must be found.
    parts = [normalize(p) for p in re.split(r"\.\.\.|…", quote) if p.strip()]
    source = normalize(text)
    for part in parts:
        if part in source:
            continue
        if fuzz.partial_ratio(part, source) < MIN_SIMILARITY:
            return False
    # A near match is not enough if a number changed ("Rs.8,000" vs "Rs.9,000").
    return numbers_in(quote) <= numbers_in(text)


def check_citations(citations: list[Citation], chunks: list[Chunk]) -> list[CheckedCitation]:
    checked = []
    for c in citations:
        if not 1 <= c.source <= len(chunks):
            checked.append(CheckedCitation(c.source, None, None, c.quote, verified=False))
            continue
        chunk = chunks[c.source - 1]  # sources are numbered from 1 in the prompt
        ok = quote_in_text(c.quote, chunk.text)
        checked.append(CheckedCitation(c.source, chunk.doc_id, chunk.page, c.quote, ok))
    return checked
