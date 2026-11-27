import json

import httpx
import numpy as np
import pytest

from chronos.api import create_app
from chronos.artifacts import build_index
from test_artifacts import FixtureEncoder, corpus
from test_llm import completion


def test_app_from_env_loads_numbered_groq_keys_in_order(monkeypatch):
    from chronos import api

    monkeypatch.setattr(api.os, "environ", {
        "GROQ_API_KEY_10": "tenth",
        "GROQ_API_KEY2": "second",
        "GROQ_API_KEY": "primary",
        "GROQ_API_KEY_OTHER": "ignored",
    })
    monkeypatch.setattr(api, "create_app", lambda directory, **kwargs: kwargs)
    config = api.app_from_env()
    assert config["api_key"] == "primary"
    assert config["api_keys"] == ("second", "tenth")


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_ask_runs_real_retrieval_with_mock_groq(tmp_path, monkeypatch):
    monkeypatch.setattr("chronos.artifacts.E5Encoder", lambda *_: FixtureEncoder())
    directory = build_index(tmp_path, tmp_path / "artifacts", corpus(tmp_path, (
        "Almgren held office in 1965.", "Almgren held OFFICE in 1965.",
    )))

    class QueryEncoder(FixtureEncoder):
        def encode_queries(self, texts):
            vector = np.zeros((1, 768), dtype=np.float32)
            vector[0, 0] = 1
            return vector

    monkeypatch.setattr("chronos.api.E5Encoder", QueryEncoder)
    calls = []

    def mock(request):
        data = json.loads(request.content)
        calls.append(data["response_format"]["json_schema"]["name"])
        payload = json.loads(data["messages"][1]["content"])
        if calls[-1] == "TemporalQuery":
            if payload["question"] == "timeout":
                raise httpx.ReadTimeout("timeout", request=request)
            if payload["question"] == "quota":
                return httpx.Response(429)
            if payload["question"] == "bad JSON":
                return httpx.Response(200, content=b"{")
            if payload["question"] == "Before he retired?":
                return completion({
                    "subject": "Almgren", "relation": "position_held", "operator": "BETWEEN_EVENTS",
                    "start": None, "end": None, "anchors": ["he retired"], "coverage": "ANY",
                })
            return completion({
                "subject": "Almgren", "relation": "position_held", "operator": "AT",
                "start": "1965-08" if "Aug" in payload["question"] else "1965",
                "end": None, "anchors": [], "coverage": "ANY",
            })
        if calls[-1] == "DirectAnswer":
            return completion({"answer": None})
        return completion({"facts": [{
            "source_id": source["source_id"], "subject": "Almgren",
            "relation": "position_held", "object": source["text"].split()[2], "kind": "POINT",
            "start": "1965", "end": None, "polarity": "AFFIRMED", "quote": source["text"],
        } for passage in payload["passages"] for source in passage["spans"]
            if source["text"].startswith("Almgren")]})

    app = create_app(directory, api_key="secret", transport=httpx.MockTransport(mock))
    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=transport, base_url="http://test",
    ) as client:
        assert (await client.get("/health")).status_code == 200
        assert (await client.post("/api/v1/retrieve", json={"question": "Almgren"})).status_code == 404
        response = await client.post("/api/v1/ask", json={"question": "What office did Almgren hold in 1965?"})
        assert response.status_code == 200
        result = response.json()
        assert result["status"] == "SUPPORTED"
        assert len(result["answers"]) == 1
        assert {item["quote"] for item in result["evidence"]} == {
            "Almgren held office in 1965.", "Almgren held OFFICE in 1965.",
        }
        assert {item["answer"] for item in result["evidence"]} == set(result["answers"])
        assert calls == ["TemporalQuery", "FactBatch"]
        detailed = await client.post("/api/v1/ask/trace", json={"question": "What office did Almgren hold in 1965?"})
        assert detailed.status_code == 200
        body = detailed.json()
        assert body["result"] == result
        assert set(result) == {"status", "answer", "answers", "retrieval_mode", "evidence", "conflicts"}
        trace = body["trace"]
        assert trace["query"]["start"] == "1965"
        assert [hit["rank"] for hit in trace["retrieval"]] == [1, 2]
        assert {hit["passage_id"] for hit in trace["retrieval"]} == {e["passage_id"] for e in result["evidence"]}
        assert trace["extraction"][0]["decision"] == "direct"
        assert trace["reasoning"]["facts"][0]["temporal_match"] == "MATCH"
        assert trace["reasoning"]["recovery_attempted"] is False
        assert calls == ["TemporalQuery", "FactBatch"] * 2
        partial = {"question": "What office did Almgren hold in Aug 1965?"}
        response = await client.post("/api/v1/ask/trace", json=partial)
        assert response.status_code == 200 and response.json()["result"]["status"] == "TENTATIVE"
        assert response.json()["result"]["evidence"]
        reasoning = response.json()["trace"]["reasoning"]
        assert reasoning["recovery_attempted"] and reasoning["partial_time_attempted"]
        assert reasoning["answer_hint"] is None
        assert reasoning["before_recovery"] == reasoning["after_recovery"] == []
        strict = await client.post("/api/v1/ask", json=partial | {"allow_partial_time": False})
        assert strict.status_code == 200 and strict.json()["status"] == "INSUFFICIENT_EVIDENCE"
        abstention = await client.post("/api/v1/ask", json={"question": "Before he retired?"})
        assert abstention.status_code == 200
        assert abstention.json()["status"] == "INSUFFICIENT_EVIDENCE"
        assert calls[-1] == "TemporalQuery"
        detailed = await client.post("/api/v1/ask/trace", json={"question": "Before he retired?"})
        assert detailed.json()["trace"]["query"]["operator"] == "BETWEEN_EVENTS"
        assert detailed.json()["trace"]["retrieval"] is None
        for question, status, code in [
            ("  ", 422, "INVALID_INPUT"), ("timeout", 504, "GROQ_TIMEOUT"),
            ("quota", 429, "GROQ_RATE_LIMIT"), ("bad JSON", 502, "GROQ_INVALID_OUTPUT"),
        ]:
            response = await client.post("/api/v1/ask", json={"question": question})
            assert response.status_code == status
            assert response.json() == {"error": {"code": code}}
    assert calls.count("FactBatch") == 4
    assert calls.count("TemporalQuery") == 10


@pytest.mark.anyio
async def test_server_reports_missing_dependencies(tmp_path):
    app = create_app(tmp_path / "missing", api_key="")
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test",
    ) as client:
        page = await client.get("/")
        assert page.status_code == 200
        assert page.headers["content-type"].startswith("text/html")
        assert '<label for="question">' in page.text
        for asset in ("styles.css", "app.js", "details.js"):
            assert (await client.get(f"/assets/{asset}")).status_code == 200
        health = await client.get("/health")
        assert health.status_code == 503
        assert health.json()["components"]["index"] == "unavailable"
        response = await client.post("/api/v1/ask", json={"question": "Where in 1967?"})
        assert response.json() == {
            "error": {"code": "INDEX_NOT_READY"},
        }
