from types import SimpleNamespace

import pytest

from chronos.challenge import challenge_answer
from chronos.llm import ProviderError
from chronos.passages import Passage


@pytest.mark.parametrize(("baseline", "text", "quote", "reason", "expected"), [
    ("Old Team", "Alice played for Old Team from 2008 to 2010. Alice played for New Team in 2011.",
     "Alice played for Old Team from 2008 to 2010.", "outside_period", "New Team"),
    ("Old Team", "Alice played for Old Team in 2011. Alice played for New Team in 2011.",
     None, "insufficient", "Old Team"),
    ("Old Team", "Alice played for Old Team in 2009. Alice played for New Team in 2011.",
     "Alice left Old Team in 2009.", "outside_period", "Old Team"),
    (None, "Alice played for New Team in 2011.", None, None, "New Team"),
    ("Old Team", "Alice played for New Team in 2011.", None, "error", "Old Team"),
])
def test_challenge_requires_grounded_counterevidence(baseline, text, quote, reason, expected):
    def structured(schema, prompt, payload, **kwargs):
        if schema.__name__ == "DirectAnswer":
            return schema(answer=baseline)
        if schema.__name__ == "TemporalQuery":
            return schema(subject="Alice", relation="played_for", operator="AT",
                          start="2011", end=None, anchors=[], coverage="ANY")
        assert schema.__name__ == "BaselineChallenge" and reason is not None
        return schema(reason=reason, quote=quote)

    def extract(schema, prompt, payload, **kwargs):
        assert schema.__name__ == "FactBatch"
        if reason == "error":
            raise ProviderError("GROQ_INVALID_OUTPUT")
        return schema.model_validate({"facts": [{
            "source_id": "1.2" if ". Alice" in text else "1",
            "subject": "Alice", "object": "New Team", "relation": "played_for",
            "kind": "POINT", "start": "2011", "end": None, "polarity": "AFFIRMED",
            "quote": "Alice played for New Team in 2011.",
        }]})

    passages = [Passage("p", "d", "c", 0, text, "", "", None)]
    trace = {}
    answer = challenge_answer(SimpleNamespace(structured=structured), SimpleNamespace(structured=extract),
                              "Who did Alice play for in 2011?", passages, trace)
    assert answer == expected
    assert trace["baseline_answer"] == baseline
    assert trace["baseline_overridden"] == (baseline != expected)
