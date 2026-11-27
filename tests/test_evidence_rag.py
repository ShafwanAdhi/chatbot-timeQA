from types import SimpleNamespace

import pytest

from chronos.passages import Passage


@pytest.mark.parametrize(("first", "second", "expected", "calls"), [
    ("SUPPORTED", None, "Chief of Staff", 1),
    ("OUTSIDE_PERIOD", "SUPPORTED", "Chief of Staff", 2),
    ("INSUFFICIENT", "INSUFFICIENT", None, 2),
])
def test_evidence_rag_expands_only_without_support(first, second, expected, calls):
    from chronos.evidence_rag import evidence_answer

    def hit(pid, year):
        return SimpleNamespace(passage=Passage(
            pid, "doc", "ctx", 0, f"Alice held Chief of Staff in {year}.", "", "", None,
        ))

    base = hit("base", 2016 if first == "SUPPORTED" else 2010)
    neighbor = hit("next", 2016 if second == "SUPPORTED" else 2012)
    context = object()
    attempts = []
    expansions = []

    def structured(schema, prompt, payload, *, check, **kwargs):
        rounds = (first, second)
        evidence = payload["passages"][-1]
        support = rounds[len(attempts)]
        attempts.append(payload)
        result = schema.model_validate(dict(
            candidates=[dict(answer="Chief of Staff", passage_id=evidence["id"], quote=evidence["text"],
                             verdict=support)],
            selected=1 if support == "SUPPORTED" else None,
        ))
        check(result)
        return result

    def expand(hits, query, *, source):
        assert query is None and source is context
        expansions.append(query)
        return hits + [neighbor]

    trace = {}
    answer, hits = evidence_answer(SimpleNamespace(structured=structured),
                                   SimpleNamespace(expand_history=expand),
                                   "What position did Alice hold in 2016?", [base], context, trace)
    assert answer == expected
    assert len(attempts) == calls and len(expansions) == calls - 1
    assert len(hits) == calls
    assert trace["initial_answer"] == ("Chief of Staff" if calls == 1 else None)


def test_evidence_rejects_fabricated_quote():
    from chronos.evidence_rag import EvidenceSelection, validate_selection

    result = EvidenceSelection.model_validate({
        "candidates": [dict(answer="Mayor", passage_id="p", quote="Alice became Mayor in 2016.",
                            verdict="SUPPORTED")],
        "selected": 1,
    })
    with pytest.raises(ValueError, match="quote"):
        validate_selection(result, {"p": "Alice became Mayor in 2010."})


def test_invalid_expansion_query_is_a_model_error_not_abstention():
    from chronos.evidence_rag import evidence_answer
    from chronos.llm import ProviderError

    def structured(schema, *args, **kwargs):
        if schema.__name__ == "EvidenceSelection":
            return schema(candidates=[], selected=None)
        raise ProviderError("GROQ_INVALID_OUTPUT", "TemporalQuery")

    hit = SimpleNamespace(passage=Passage("p", "doc", "ctx", 0, "Alice.", "", "", None))
    retriever = SimpleNamespace(expand_history=lambda hits, *args, **kwargs: hits)
    trace = {}
    with pytest.raises(ProviderError, match="GROQ_INVALID_OUTPUT"):
        evidence_answer(SimpleNamespace(structured=structured), retriever, "What position did Alice hold?",
                        [hit], object(), trace)
    assert trace["initial_answer"] is None
    assert trace["expansion_error"] == "GROQ_INVALID_OUTPUT"
