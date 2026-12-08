from links import load_documents, page_link  # ui/ is on the pytest path (pyproject.toml)


def test_page_link_opens_the_cited_page(tmp_path):
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        "documents:\n  - doc_id: spi_pn_2026_27\n    title: SPI\n"
        "    url: https://cms.tn.gov.in/x/spi.pdf\n",
        encoding="utf-8",
    )
    docs = load_documents(manifest)

    assert page_link(docs["spi_pn_2026_27"], 29) == "https://cms.tn.gov.in/x/spi.pdf#page=29"
    assert page_link(None, 29) is None
