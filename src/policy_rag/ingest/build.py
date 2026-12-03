"""Build index/chunks.jsonl from the documents listed in data/manifest.yaml.

Downloads any PDF that is missing, checks every file's SHA-256 against the
manifest, then parses and chunks each document.

Run: uv run python -m policy_rag.ingest.build
"""

import hashlib
import json
import logging
from dataclasses import asdict
from pathlib import Path

import httpx
import yaml

from policy_rag.ingest.chunk import chunk_pages
from policy_rag.ingest.parse import parse_pdf

log = logging.getLogger(__name__)

MANIFEST = Path("data/manifest.yaml")
RAW_DIR = Path("data/raw")
CHUNKS_FILE = Path("index/chunks.jsonl")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def get_pdf(doc: dict, raw_dir: Path) -> Path:
    path = raw_dir / doc["filename"]
    if not path.exists():
        log.info("downloading %s", doc["url"])
        response = httpx.get(doc["url"], follow_redirects=True, timeout=120)
        response.raise_for_status()
        raw_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)

    # A changed file would silently change every answer and citation, so stop here.
    actual = sha256_of(path)
    if actual != doc["sha256"]:
        raise ValueError(f"{path.name}: sha256 {actual} does not match the manifest")
    return path


def build(manifest: Path = MANIFEST, raw_dir: Path = RAW_DIR, out: Path = CHUNKS_FILE) -> int:
    docs = yaml.safe_load(manifest.read_text(encoding="utf-8"))["documents"]
    out.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    with out.open("w", encoding="utf-8") as f:
        for doc in docs:
            pages = parse_pdf(get_pdf(doc, raw_dir), doc["doc_id"])
            chunks = chunk_pages(pages)
            for chunk in chunks:
                f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
            log.info("%s: %d pages, %d chunks", doc["doc_id"], len(pages), len(chunks))
            total += len(chunks)

    log.info("wrote %d chunks to %s", total, out)
    return total


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    build()
