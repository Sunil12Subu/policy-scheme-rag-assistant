from policy_rag.generation.prompts import build_user_message
from policy_rag.ingest.chunk import Chunk

CHUNKS = [
    Chunk("swwe_pn_2026_27:p23", "swwe_pn_2026_27", 23, "Thozhi hostels offer short stays."),
    Chunk("spi_pn_2026_27:p29", "spi_pn_2026_27", 29, "Stipend of Rs.9,000 per month."),
]


def test_sources_are_numbered_from_one_with_page():
    message = build_user_message("Can I stay for two days?", CHUNKS)

    assert "[Source 1] (swwe_pn_2026_27, page 23)\nThozhi hostels" in message
    assert "[Source 2] (spi_pn_2026_27, page 29)" in message
    assert message.endswith("Question: Can I stay for two days?")
