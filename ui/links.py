"""Turn citations into links to the exact PDF page on tn.gov.in."""

from pathlib import Path

import yaml


def load_documents(manifest: Path) -> dict[str, dict]:
    docs = yaml.safe_load(manifest.read_text(encoding="utf-8"))["documents"]
    return {d["doc_id"]: d for d in docs}


def page_link(doc: dict | None, page: int | None) -> str | None:
    # "#page=N" opens the PDF at that page in Chrome, Edge and Firefox.
    if doc is None or page is None:
        return None
    return f"{doc['url']}#page={page}"
