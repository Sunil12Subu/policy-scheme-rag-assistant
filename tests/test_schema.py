from policy_rag.generation.schema import Answer


def test_answer_parses_model_output():
    raw = """{
        "answer_found": true,
        "answer": "Rs.9,000 per month: Rs.8,100 from GoI and Rs.900 from the host industry.",
        "citations": [{"source": 2, "quote": "a monthly stipend of Rs.9,000"}]
    }"""
    answer = Answer.model_validate_json(raw)

    assert answer.answer_found
    assert answer.citations[0].source == 2


def test_schema_has_no_open_ended_objects():
    # Structured outputs need every object to list its keys (no free-form dicts).
    schema = Answer.model_json_schema()
    assert set(schema["properties"]) == {"answer_found", "answer", "citations"}
    assert set(schema["$defs"]["Citation"]["properties"]) == {"source", "quote"}
