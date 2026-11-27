from types import SimpleNamespace

import pytest

from chronos.passages import Passage
from chronos.pipeline import ask


@pytest.mark.parametrize("hint", [None, "Chief of Staff"])
def test_legacy_reuses_direct_result_and_splits_extraction_model(hint):
    from chronos.extraction import FactBatch
    from chronos.llm import DirectAnswer
    from chronos.temporal import TemporalQuery

    passage = Passage("p", "d", "c", 0, "Alice served as Chief of Staff in 2016.", "", "", None)
    retriever = SimpleNamespace(retrieve=lambda *args, **kwargs: [SimpleNamespace(passage=passage)])
    calls = []

    def extract(schema, prompt, payload, **kwargs):
        assert schema is FactBatch
        calls.append(payload.get("answer_hint"))
        return FactBatch(facts=[])

    def model(schema, prompt, payload, **kwargs):
        assert schema is TemporalQuery
        return TemporalQuery(subject="Alice", relation="position_held", operator="AT",
                             start="2016", end=None, anchors=[], coverage="ANY")

    answer = ask(retriever, SimpleNamespace(structured=model), "What position did Alice hold in 2016?",
                 extractor=SimpleNamespace(structured=extract), baseline=DirectAnswer(answer=hint),
                 allow_unverified_answer=True)
    assert calls == ([None, hint] if hint else [None])
    assert answer.answers == ([hint] if hint else [])


@pytest.mark.parametrize(("base_kind", "expansion"), [
    ("MATCH", None), ("UNKNOWN", "neighbors"), ("EMPTY", "relation"),
])
def test_relation_history_expands_only_when_first_pass_lacks_a_match(base_kind, expansion):
    base = Passage("base", "d", "c", 0, "Alice played for Old Team in 2011.", "", "", None)
    extra = Passage("extra", "d", "c", 1, "Alice played for New Team in August 2011.", "", "", None)
    expected = "Old Team" if expansion is None else "New Team"
    requests = []

    def structured(schema, prompt, payload, **kwargs):
        requests.append(schema.__name__)
        if schema.__name__ == "TemporalQuery":
            return schema.model_validate(dict(subject="Alice", relation="played_for", operator="AT",
                                              start="2011-08", end=None, anchors=[], coverage="ANY"))
        if schema.__name__ == "FactBatch":
            return schema.model_validate({"facts": []})
        if schema.__name__ == "DirectAnswer":
            return schema.model_validate({"answer": None})
        if schema.__name__ == "AnchoredBatch":
            assert "question" not in payload and "query" not in payload
            first = len(payload["spans"]) == 1
            ix = 1 if first else 2
            return schema.model_validate({"claims": [] if first and base_kind == "EMPTY" else [
                dict(object="Old Team" if first else "New Team", kind="THROUGHOUT_YEAR" if first and base_kind == "MATCH" else "POINT",
                     polarity="AFFIRMED", relation_span_id=ix, adjacent_span_id=None,
                     start_date_id=ix, end_date_id=None),
            ]})
        assert schema.__name__ == "FactReview"
        return schema.model_validate({"supported": [1], "rejected": []})

    modes = []

    def expand(hits, query, *, source):
        modes.append("neighbors" if query is None else "relation")
        assert query in (None, "Alice played for")
        return hits + [SimpleNamespace(passage=extra)]

    if base_kind == "MATCH":
        base = Passage("base", "d", "c", 0, "Alice played for Old Team throughout 2011.", "", "", None)
    retriever = SimpleNamespace(retrieve=lambda *a, **kw: [SimpleNamespace(passage=base)],
                                expand_history=expand)
    trace = {}
    answer = ask(retriever, SimpleNamespace(structured=structured), "Who did Alice play for in August 2011?",
                 relation_history=True, trace=trace)
    assert answer.status == "SUPPORTED" and answer.answers == [expected]
    assert answer.evidence[0].passage_id == ("base" if expansion is None else "extra")
    assert modes == ([expansion] if expansion else [])
    assert requests.count("AnchoredBatch") == (2 if expansion else 1)
    assert requests.count("FactReview") == 1
    assert trace["answers_before_history"] == []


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


@pytest.mark.parametrize(("text", "status"), [
    ("Alice joined AIK in 2011.", "UNVERIFIED"),
    ("Alice joined Ajax in 2011.", "INSUFFICIENT_EVIDENCE"),
    ("Alice never played for AIK in 2011.", "INSUFFICIENT_EVIDENCE"),
    ("Alice met AIK in 2011. Alice never played for AIK in 2011.", "INSUFFICIENT_EVIDENCE"),
])
def test_unverified_answer_reuses_proposal_and_requires_a_nonnegative_reference(text, status):
    passage = Passage("p", "d", "c", 0, text, "", "", None)
    denial = dict(source_id="1.2", subject="Alice", object="AIK", relation="played_for",
                  kind="POINT", start="2011", end=None, polarity="NEGATED",
                  quote="Alice never played for AIK in 2011.")
    responses = iter([
        ("TemporalQuery", dict(subject="Alice", relation="played_for", operator="AT",
                               start="2011", end=None, anchors=[], coverage="ANY")),
        ("FactBatch", {"facts": [denial] if "Alice met" in text else []}),
        ("DirectAnswer", {"answer": "AIK"}),
        ("FactBatch", {"facts": []}),
    ] + ([("DirectAnswer", {"answer": None})] if status == "INSUFFICIENT_EVIDENCE" and "Alice met" not in text else []))

    def structured(schema, prompt, payload, **kwargs):
        name, response = next(responses)
        assert schema.__name__ == name
        return schema.model_validate(response)

    trace = {}
    answer = ask(SimpleNamespace(retrieve=lambda *a, **kw: [SimpleNamespace(passage=passage)]),
                 SimpleNamespace(structured=structured), "Who did Alice play for in 2011?",
                 allow_unverified_answer=True, trace=trace)
    assert answer.status == status
    assert [item.quote for item in answer.evidence] == ([text] if status == "UNVERIFIED" else [])
    assert trace["answers_before_unverified"] == []
    assert next(responses, None) is None


def test_unverified_proposal_can_use_the_sources_wording():
    quote = "Alice was elected to the state senate in 2011."
    passage = Passage("p", "d", "c", 0, quote, "", "", None)
    responses = iter([
        ("TemporalQuery", dict(subject="Alice", relation="position_held", operator="AT",
                               start="2011", end=None, anchors=[], coverage="ANY")),
        ("FactBatch", {"facts": []}),
        ("DirectAnswer", {"answer": "State Senator"}),
        ("FactBatch", {"facts": []}),
        ("DirectAnswer", {"answer": "state senate"}),
    ])

    def structured(schema, prompt, payload, **kwargs):
        name, response = next(responses)
        assert schema.__name__ == name
        if response == {"answer": "state senate"}:
            assert payload["answer_hint"] == "State Senator"
        return schema.model_validate(response)

    answer = ask(SimpleNamespace(retrieve=lambda *a, **kw: [SimpleNamespace(passage=passage)]),
                 SimpleNamespace(structured=structured), "What position did Alice hold in 2011?",
                 allow_unverified_answer=True)
    assert answer.status == "UNVERIFIED"
    assert answer.answers == ["state senate"]
    assert answer.evidence[0].quote == quote
    assert next(responses, None) is None


@pytest.mark.parametrize(("allow", "approved", "status"), [
    (False, False, "INSUFFICIENT_EVIDENCE"),
    (True, False, "INSUFFICIENT_EVIDENCE"),
    (True, True, "TENTATIVE"),
])
def test_partial_time_returns_tentative_answer_only_after_review(allow, approved, status):
    quote = "Alice appeared for AIK in 2011."
    passage = Passage("p", "d", "c", 0, quote, "", "", None)
    candidate = dict(source_id="1", subject="Alice", object="AIK", relation="played_for",
                     kind="POINT", start="2011", end=None, polarity="AFFIRMED", quote=quote)
    responses = iter([
        ("TemporalQuery", dict(subject="Alice", relation="played_for", operator="AT",
                               start="2011-08", end=None, anchors=[], coverage="ANY")),
        ("FactBatch", {"facts": [candidate]}),
        ("DirectAnswer", {"answer": None}),
    ] + ([("FactReview", {"supported": [1] if approved else [], "rejected": []})] if allow else []))

    def structured(schema, prompt, payload, **kwargs):
        name, response = next(responses)
        assert schema.__name__ == name
        return schema.model_validate(response)

    answer = ask(SimpleNamespace(retrieve=lambda *a, **kw: [SimpleNamespace(passage=passage)]),
                 SimpleNamespace(structured=structured), "Who did Alice play for in Aug 2011?",
                 allow_partial_time=allow)
    assert answer.status == status
    assert answer.answers == (["AIK"] if approved else [])
    assert [item.quote for item in answer.evidence] == ([quote] if approved else [])
    assert next(responses, None) is None


@pytest.mark.parametrize(("recovery", "approved"), [(False, True), (True, True), (True, False)])
def test_scoped_time_reviews_repaired_fact_in_both_extraction_paths(recovery, approved):
    quote = "In 1991 Alice was appointed for two years as guest professor at Acme."
    hit = SimpleNamespace(passage=Passage("p", "d", "c", 0, quote, "", "", None))
    query = ("TemporalQuery", dict(subject="Alice", relation="employer", operator="AT",
                                   start="1991", end=None, anchors=[], coverage="ANY"))
    claim = ("FactBatch", {"facts": [dict(source_id="1", subject="Alice", relation="employer",
                                        object="Acme", kind="INTERVAL", start="1991", end="1993",
                                        polarity="AFFIRMED", quote=quote)]})
    review = ("FactReview", {"supported": [1] if approved else [],
                             "rejected": [] if approved else [{"id": 1, "reason": "time"}]})
    steps = [query]
    if recovery:
        steps.extend([("FactBatch", {"facts": []}), ("DirectAnswer", {"answer": "Acme"})])
    steps.extend([claim, review])
    if not recovery and not approved:
        steps.append(("DirectAnswer", {"answer": None}))
    responses = iter(steps)

    def structured(schema, prompt, payload, **kwargs):
        name, response = next(responses)
        assert schema.__name__ == name
        if name == "FactReview":
            proof, = payload["claims"]
            assert proof["fact"]["kind"] == "POINT" and proof["fact"]["end"] is None
            assert proof["anchors"]["start"]["value"] == "1991"
        return schema.model_validate(response)

    trace = {}
    answer = ask(SimpleNamespace(retrieve=lambda *a, **kw: [hit]),
                 SimpleNamespace(structured=structured), "Who employed Alice in 1991?",
                 fact_strategy="scoped-time", trace=trace)
    assert answer.answers == (["Acme"] if approved else [])
    assert [item.quote for item in answer.evidence] == ([quote] if approved else [])
    stage = trace["recovery"] if recovery else trace
    verdict, = stage["review"]
    assert verdict["reason"] == ("supported" if approved else "time")
    assert verdict["anchors"]["start"]["text"] == "1991"


@pytest.mark.parametrize(("subject", "relation", "question", "start", "end", "text", "claim", "verdict", "expected"), [
    ("Alice", "played_for", "Who did Alice play for from 2011 to 2013?", "2011", "2013",
     "Alice started in the first home game of the 2011 season. AIK won the match.",
     ("AIK", "POINT", "1.1", "1.2", "1.1.1", None), None, "AIK"),
    ("Robin Millhouse", "position_held", "What position did Robin Millhouse take after Feb 2014?", "2014-02", None,
     "Robin Millhouse served as judge of High Court of Tuvalu from February 2014 and March 2015.",
     ("judge of High Court of Tuvalu", "INTERVAL", "1.1", None, "1.1.1", "1.1.2"), None,
     "judge of High Court of Tuvalu"),
    ("Ali Ahamada", "played_for", "Who did Ali Ahamada play for in Sep 2017?", "2017-09", None,
     "Ali Ahamada was the Comoros first choice goalkeeper throughout 2017.",
     ("Comoros", "THROUGHOUT_YEAR", "1.1", None, "1.1.1", None), None, "Comoros"),
    ("Brownson", "employer", "Who did Brownson work for in 1947?", "1947", None,
     "The CMR dissolved in 1947. Brownson then became secretary for the SCTI.",
     ("SCTI", "POINT", "1.2", "1.1", "1.1.1", None), "time", None),
    ("Mato Neretljak", "played_for", "Who did Mato Neretljak play for in Feb 2000?", "2000-02", None,
     "In 2000, Mato Neretljak transferred to NK Osijek for which he played until 2002.",
     ("NK Osijek", "INTERVAL", "1.1", None, "1.1.1", "1.1.2"), "skip", None),
    ("Alice", "played_for", "Who did Alice play for in 2011?", "2011", None,
     "Alice went home in 2011. Alice took a walk. Alice played for AIK.",
     ("AIK", "POINT", "1.3", "1.1", "1.1.1", None), "skip", None),
    ("Robin Millhouse", "position_held", "What position did Robin Millhouse take after Feb 2014?", "2014-02", None,
     "Robin Millhouse served as judge of High Court of Tuvalu from February 2014 and March 2015.",
     ("judge of the High Court of Tuvalu", "INTERVAL", "1.1", None, "1.1.1", "1.1.2"), None,
     "judge of High Court of Tuvalu"),
    ("Alice", "played_for", "Who did Alice play for in 2011?", "2011", None,
     "Alice played for AIK in 2011. Alice took a walk. Another match took place.",
     ("AIK", "POINT", "1.1", "1.3", "1.1.1", None), None, "AIK"),
    ("Alice", "played_for", "Who did Alice play for in 2011?", "2011", None,
     "Alice played for AIK in 2011. Alice took a walk. Another match took place.",
     ("AIK Academy", "POINT", "1.1", "1.3", "1.1.1", None), "skip", None),
])
def test_anchored_extraction_checks_source_time_and_verifier(
    subject, relation, question, start, end, text, claim, verdict, expected,
):
    obj, kind, relation_span, adjacent_span, start_ref, end_ref = claim
    passage = Passage("p", "d", "c", 0, text, "", "", None)
    calls = []

    def structured(schema, prompt, payload, **kwargs):
        name = schema.__name__
        calls.append(name)
        if name == "TemporalQuery":
            operator = "BETWEEN" if end else "AFTER" if " after " in question else "AT"
            return schema.model_validate(dict(subject=subject, relation=relation, operator=operator,
                                              start=start, end=end, coverage="ANY", anchors=[]))
        if name == "AnchoredBatch":
            assert payload["question"] == question
            assert payload["spans"][0]["dates"][0]["id"] == 1
            span_ids = {"1.1": 1, "1.2": 2, "1.3": 3, None: None}
            date_ids = {"1.1.1": 1, "1.1.2": 2, None: None}
            return schema.model_validate({"claims": [dict(object=obj, kind=kind, polarity="AFFIRMED",
                relation_span_id=span_ids[relation_span], adjacent_span_id=span_ids[adjacent_span],
                start_date_id=date_ids[start_ref], end_date_id=date_ids[end_ref])]})
        assert name == "FactReview" and verdict != "skip"
        assert payload["claims"][0]["anchors"]["start"]
        return schema.model_validate({"supported": [] if verdict else [1],
                                      "rejected": [{"id": 1, "reason": verdict}] if verdict else []})

    trace = {}
    answer = ask(SimpleNamespace(retrieve=lambda *a, **kw: [SimpleNamespace(passage=passage)]),
                 SimpleNamespace(structured=structured), question, fact_strategy="anchored", trace=trace)
    assert answer.answers == ([expected] if expected else [])
    assert all(item.quote in text and item.passage_id == "p" for item in answer.evidence)
    assert calls == ["TemporalQuery", "AnchoredBatch"] + ([] if verdict == "skip" else ["FactReview"])
    record = trace["candidate_decisions"][0]
    if "fact" in record:
        anchor = record["anchors"]["start"]
        quote = record["fact"]["quote"]
        assert quote[anchor["offset"]:].startswith(anchor["text"])
    if verdict == "time":
        assert trace["review"][0]["reason"] == "time"
