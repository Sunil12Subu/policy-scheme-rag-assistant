from reportlab.lib.pagesizes import A5
from reportlab.pdfgen import canvas

from policy_rag.ingest.parse import looks_garbled, parse_pdf

VISIBLE = "The scheme provides Rs.1,000 per month to eligible women heads of families."
HIDDEN = "Text from the previous page that sits outside the visible page box."


def make_pdf(path):
    c = canvas.Canvas(str(path), pagesize=A5)
    # Page 1: visible text, plus hidden text left of the page edge (like the real policy notes)
    c.drawString(40, 500, VISIBLE)
    c.drawString(40, 480, VISIBLE)
    c.drawString(-350, 500, HIDDEN)
    c.showPage()
    # Page 2: almost empty, like a cover or divider page
    c.drawString(40, 500, "Annexure")
    c.showPage()
    c.save()


def test_keeps_only_visible_text(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    make_pdf(pdf_path)

    pages = parse_pdf(pdf_path, "sample")

    assert len(pages) == 1
    assert pages[0].page == 1
    assert "Rs.1,000 per month" in pages[0].text
    assert "previous page" not in pages[0].text


def test_garbled_detection():
    normal = (
        "The Committee facilitates objective examination of appeals and supports informed "
        "decision-making by the Government in accordance with the provisions of the Act. "
        "A monthly allowance of Rs.1,000 is credited to eligible women heads of families."
    )
    assert looks_garbled("AAnnnniimmaattiioonn,, VViissuuaall EEffffeeccttss")
    assert not looks_garbled(normal)
