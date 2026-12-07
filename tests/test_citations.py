import pytest

from policy_rag.citations import check_citations, quote_in_text
from policy_rag.generation.schema import Citation
from policy_rag.ingest.chunk import Chunk

PAGE = (
    "Under this scheme, the selected interns are provided a monthly stipend of Rs.9,000, "
    "of which Rs.8,100 is borne by the Government of India and Rs.900 by the host industry. "
    "The internship is for a period of twelve months."
)


@pytest.mark.parametrize(
    "quote",
    [
        "a monthly stipend of Rs.9,000",  # exact
        "A MONTHLY   stipend of Rs.9,000",  # case and spacing
        "Rs.8,100 is borne by the Government of India and Rs.900 by the host industry",
        "monthly stipend of Rs.9,000 ... for a period of twelve months",  # joined with ...
        "the selected interns are provided a monthly stipend of Rs.9000",  # comma in number
    ],
)
def test_quotes_that_should_pass(quote):
    assert quote_in_text(quote, PAGE)


@pytest.mark.parametrize(
    "quote",
    [
        "a monthly stipend of Rs.8,000",  # changed number
        "interns get Rs.9,000 every month from the government",  # paraphrase
        "The internship is for a period of six months",  # changed word
        "stipend of Rs.9,000 ... free laptop for every intern",  # second part made up
    ],
)
def test_quotes_that_should_fail(quote):
    assert not quote_in_text(quote, PAGE)


def test_curly_quotes_and_dashes_match_straight_ones():
    assert quote_in_text("the ‘Thozhi’ hostel – short stay", "The 'Thozhi' hostel - short stay.")


CHUNKS = [
    Chunk("x:p1", "x", 1, "Something unrelated about housing."),
    Chunk("spi:p29", "spi_pn_2026_27", 29, PAGE),
]


def test_check_maps_source_number_to_page():
    [checked] = check_citations([Citation(source=2, quote="monthly stipend of Rs.9,000")], CHUNKS)

    assert checked.verified
    assert (checked.doc_id, checked.page) == ("spi_pn_2026_27", 29)


def test_quote_from_the_wrong_source_fails():
    [checked] = check_citations([Citation(source=1, quote="monthly stipend of Rs.9,000")], CHUNKS)
    assert not checked.verified


def test_source_number_out_of_range_fails():
    [checked] = check_citations([Citation(source=7, quote="anything")], CHUNKS)
    assert not checked.verified
    assert checked.page is None
