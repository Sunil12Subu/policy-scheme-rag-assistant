from policy_rag.ingest.chunk import MAX_WORDS, chunk_pages, clean_text
from policy_rag.ingest.parse import Page


def test_clean_text_drops_page_numbers_and_joins_lines():
    raw = "A total built-\nup area of 62,174 sq. ft.\nhas been allotted.\n123\n123"
    assert clean_text(raw) == "A total built-up area of 62,174 sq. ft. has been allotted."


def test_normal_page_is_one_chunk():
    page = Page("swwe_pn_2026_27", 42, "Eligible women receive Rs.1,000 per month.\n39")
    chunks = chunk_pages([page])

    assert len(chunks) == 1
    assert chunks[0].chunk_id == "swwe_pn_2026_27:p42"
    assert chunks[0].page == 42


def test_long_page_is_split_but_keeps_its_page_number():
    words = [f"w{i}" for i in range(600)]
    page = Page("it_pn_2026_27", 5, " ".join(words))
    chunks = chunk_pages([page])

    assert len(chunks) > 1
    assert all(c.page == 5 for c in chunks)
    assert all(len(c.text.split()) <= MAX_WORDS for c in chunks)
    # every word of the page ends up in at least one chunk
    covered = {w for c in chunks for w in c.text.split()}
    assert covered == set(words)
