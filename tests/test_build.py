import hashlib
import json

import pytest
import yaml
from reportlab.pdfgen import canvas

from policy_rag.ingest.build import build

TEXT = "Under this scheme eligible women heads of families receive Rs.1,000 every month."


def make_corpus(tmp_path, sha256=None):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    pdf_path = raw_dir / "sample.pdf"
    c = canvas.Canvas(str(pdf_path))
    c.drawString(40, 700, TEXT)
    c.drawString(40, 680, TEXT)
    c.save()

    doc = {
        "doc_id": "sample_pn",
        "filename": "sample.pdf",
        "url": "https://example.invalid/sample.pdf",  # never called: the file already exists
        "sha256": sha256 or hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
    }
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(yaml.safe_dump({"documents": [doc]}), encoding="utf-8")
    return manifest, raw_dir


def test_build_writes_chunks(tmp_path):
    manifest, raw_dir = make_corpus(tmp_path)
    out = tmp_path / "index" / "chunks.jsonl"

    assert build(manifest, raw_dir, out) == 1

    chunk = json.loads(out.read_text(encoding="utf-8"))
    assert chunk["chunk_id"] == "sample_pn:p1"
    assert "Rs.1,000 every month" in chunk["text"]


def test_build_stops_on_changed_file(tmp_path):
    manifest, raw_dir = make_corpus(tmp_path, sha256="0" * 64)

    with pytest.raises(ValueError, match="does not match"):
        build(manifest, raw_dir, tmp_path / "chunks.jsonl")
