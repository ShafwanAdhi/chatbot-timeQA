import json

import httpx
import pytest

from chronos.llm import Groq, ProviderError, parse_query


def completion(payload):
    return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
        "content": json.dumps(payload),
    }}]})


def test_parser_retries_dates_absent_from_question_and_uses_strict_schema():
    requests = []

    def mock(request):
        requests.append(json.loads(request.content))
        return completion({
            "subject": "Ian Gibson", "relation": "position_held",
            "operator": "BEFORE", "start": "2000-04" if len(requests) == 1 else "2000-03",
            "end": None, "anchors": [], "coverage": "ANY",
        })

    with httpx.Client(transport=httpx.MockTransport(mock)) as client:
        query = parse_query(Groq("secret", client), "Jabatan Ian Gibson sebelum Maret 2000?")
    assert query.start == "2000-03"
    assert len(requests) == 2
    schema = requests[0]["response_format"]["json_schema"]
    assert schema["strict"] is True
    assert set(schema["schema"]["properties"]) == set(schema["schema"]["required"])


def test_named_after_relation_stays_distinct_from_temporal_operator():
    output = {
        "subject": "Polytechnic University", "relation": "named_after",
        "operator": "BETWEEN", "start": "1910", "end": "1922", "anchors": [],
        "coverage": "ANY",
    }
    with httpx.Client(transport=httpx.MockTransport(lambda _: completion(output))) as client:
        query = parse_query(Groq("secret", client), "What was Polytechnic University named after from 1910 to 1922?")
    assert (query.relation, query.operator) == ("named_after", "BETWEEN")


def test_provider_timeout_has_its_own_error():
    def mock(request):
        raise httpx.ReadTimeout("timeout", request=request)

    with httpx.Client(transport=httpx.MockTransport(mock)) as client:
        with pytest.raises(ProviderError, match="GROQ_TIMEOUT"):
            parse_query(Groq("secret", client), "Who held office in 1965?")


def test_parser_rejects_invented_subject():
    data = {
        "subject": "Bob", "relation": "employer", "operator": "AT",
        "start": "2001", "end": None, "anchors": [], "coverage": "ANY",
    }
    with httpx.Client(transport=httpx.MockTransport(lambda _: completion(data))) as client:
        with pytest.raises(ProviderError, match="GROQ_INVALID_OUTPUT"):
            parse_query(Groq("key", client), "Who employed Alice in 2001?")


def test_groq_schema_error_uses_the_single_validation_retry():
    replies = iter([
        httpx.Response(400, json={"error": {"code": "json_validate_failed"}}),
        completion({
            "subject": "Alice", "relation": "employer", "operator": "AT",
            "start": "2001", "end": None, "anchors": [], "coverage": "ANY",
        }),
    ])
    with httpx.Client(transport=httpx.MockTransport(lambda _: next(replies))) as client:
        assert parse_query(Groq("key", client), "Who employed Alice in 2001?").subject == "Alice"


def test_parser_rejects_reversed_explicit_cutoff():
    output = {
        "subject": "Alice", "relation": "employer", "operator": "AFTER", "start": "2001",
        "end": None, "anchors": [], "coverage": "ANY",
    }
    with httpx.Client(transport=httpx.MockTransport(lambda _: completion(output))) as client:
        with pytest.raises(ProviderError, match="GROQ_INVALID_OUTPUT"):
            parse_query(Groq("key", client), "Who employed Alice before 2001?")
