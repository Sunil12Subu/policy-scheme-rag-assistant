"""Turn a policy-note PDF into a list of pages with clean text."""

import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import pdfplumber

log = logging.getLogger(__name__)

MIN_CHARS = 100  # less text than this: cover, divider or image-only page
MAX_DOUBLED = 0.08  # share of doubled letters ("AAnnnn") that marks a garbled page


@dataclass
class Page:
    doc_id: str
    page: int  # 1-based PDF page number, as shown in a PDF viewer
    text: str


def clean_page_text(page) -> str:
    # These PDFs also store the neighbouring page's text outside the visible page box.
    # Keep only what is inside the box, then drop exact duplicate characters (fake bold).
    visible = page.within_bbox(page.bbox).dedupe_chars()
    return visible.extract_text() or ""


def looks_garbled(text: str) -> bool:
    doubled = len(re.findall(r"([A-Za-z])\1", text))
    return doubled / len(text) > MAX_DOUBLED


def parse_pdf(path: Path, doc_id: str) -> list[Page]:
    pages = []
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            text = clean_page_text(page).strip()
            if len(text) < MIN_CHARS:
                continue
            if looks_garbled(text):
                log.warning("%s p.%d skipped: garbled text", doc_id, number)
                continue
            pages.append(Page(doc_id, number, text))
    return pages


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    pdf_path = Path(sys.argv[1])
    pages = parse_pdf(pdf_path, pdf_path.stem)
    print(f"{len(pages)} pages kept")
    print(pages[len(pages) // 2].text[:500])
