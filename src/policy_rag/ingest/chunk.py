"""Split parsed pages into chunks for search. A chunk never crosses a page boundary."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from policy_rag.ingest.parse import Page

MAX_WORDS = 250  # bigger pages are split; most policy-note pages are ~100 words
OVERLAP = 50  # words repeated between neighbouring pieces of a split page


@dataclass
class Chunk:
    chunk_id: str  # e.g. "swwe_pn_2026_27:p42" or "it_pn_2026_27:p5-2"
    doc_id: str
    page: int
    text: str


def clean_text(text: str) -> str:
    # Printed page numbers sit on their own lines at the bottom of the page.
    text = re.sub(r"(\n\d{1,3})+\s*$", "", text)
    # Words broken over a line end: "built-\nup" -> "built-up"
    text = text.replace("-\n", "-")
    return " ".join(text.split())


def split_words(words: list[str]) -> list[list[str]]:
    step = MAX_WORDS - OVERLAP
    return [words[i : i + MAX_WORDS] for i in range(0, len(words) - OVERLAP, step)]


def chunk_pages(pages: list[Page]) -> list[Chunk]:
    chunks = []
    for p in pages:
        words = clean_text(p.text).split()
        if len(words) <= MAX_WORDS:
            chunks.append(Chunk(f"{p.doc_id}:p{p.page}", p.doc_id, p.page, " ".join(words)))
            continue
        for n, piece in enumerate(split_words(words), start=1):
            chunks.append(Chunk(f"{p.doc_id}:p{p.page}-{n}", p.doc_id, p.page, " ".join(piece)))
    return chunks


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]
