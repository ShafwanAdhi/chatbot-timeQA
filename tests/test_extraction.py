import httpx

from chronos.extraction import extract_facts
from chronos.llm import Groq
from chronos.passages import Passage
from test_llm import completion


def test_grounding_restores_exact_text_and_rejects_invented_evidence():
    text = "Carl Eric Almgren\n served as Chief of the Defence Staff from 1961 to 1967."
    passage = Passage("p1", "d", "context", 0, text, "hash", "idx", None)
    raw = {
        "source_id": "p1", "subject": "Carl Eric Almgren", "relation": "position_held",
        "object": "Chief of the Defence Staff", "kind": "INTERVAL",
        "start": "1961", "end": "1967", "polarity": "AFFIRMED", "quote": " ".join(text.split()),
    }
    outputs = {"facts": [
        raw, raw | {"source_id": "missing"}, raw | {"end": "1969"},
        raw | {"object": "Chief of the Army"}, raw | {"quote": "He became Chief in 1961."},
    ]}
    with httpx.Client(transport=httpx.MockTransport(lambda _: completion(outputs))) as client:
        result = extract_facts(Groq("key", client), [passage], "position_held")
    assert len(result) == 1
    assert result[0].fact.quote == text
    assert result[0].passage is passage
