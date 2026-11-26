from types import SimpleNamespace

import pytest

from chronos.passages import Passage
from chronos.pipeline import ask


@pytest.mark.parametrize("date", ["2011", "2010"])
def test_answer_proposal_needs_source_and_temporal_match(date):
    quote = f"Alice played for AIK in {date}."
    hit = SimpleNamespace(passage=Passage("p", "d", "c", 0, quote, "", "", None))
    scripts = iter([
        ("TemporalQuery", dict(subject="Alice", relation="played_for", operator="AT",
                               start="2011", end=None, anchors=[], coverage="ANY")),
        ("FactBatch", {"facts": []}),
        ("DirectAnswer", {"answer": "AIK"}),
        ("FactBatch", {"facts": [dict(source_id="1", subject="Alice", relation="played_for",
                                     object="AIK", kind="POINT", start=date, end=None,
                                     polarity="AFFIRMED", quote=quote)]}),
    ])

    def structured(schema, prompt, payload, **kwargs):
        name, response = next(scripts)
        assert schema.__name__ == name
        if "answer_hint" in payload:
            assert payload["answer_hint"] == "AIK"
        return schema.model_validate(response)

    answer = ask(SimpleNamespace(retrieve=lambda *a, **kw: [hit]),
                 SimpleNamespace(structured=structured), "Who did Alice play for in 2011?")
    assert answer.answers == (["AIK"] if date == "2011" else [])
    assert [item.quote for item in answer.evidence] == ([quote] if date == "2011" else [])
