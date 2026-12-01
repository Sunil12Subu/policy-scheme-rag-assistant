"""Quick health check for the PDFs in data/raw.

For each file: page count, SHA-256, pages with almost no text
(likely scanned images) and a text sample to eyeball.
"""

import hashlib
import sys
from pathlib import Path

import pdfplumber

MIN_CHARS = 100  # fewer characters than this = probably an image or a blank divider page


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main(folder: str = "data/raw") -> None:
    pdfs = sorted(Path(folder).glob("*.pdf"))
    if not pdfs:
        sys.exit(f"No PDFs found in {folder}")

    for path in pdfs:
        with pdfplumber.open(path) as pdf:
            texts = [(page.extract_text() or "").strip() for page in pdf.pages]

        low_text = [i + 1 for i, t in enumerate(texts) if len(t) < MIN_CHARS]
        sample = texts[len(texts) // 2][:200].replace("\n", " ")

        print(path.name)
        print(f"  pages: {len(texts)}   low-text pages: {len(low_text)} {low_text[:10]}")
        print(f"  sha256: {sha256_of(path)}")
        print(f"  sample (middle page): {sample}")
        print()


if __name__ == "__main__":
    main(*sys.argv[1:])
