import pytest

from chronos.extraction import GroundedFact, TemporalFact
from chronos.passages import Passage
from chronos.reasoner import classify, reason
from chronos.temporal import TemporalQuery


def query(operator="AT", start="1967", end=None, coverage="ANY"):
    return TemporalQuery(subject="Carl Eric Almgren", relation="position_held",
                         operator=operator, start=start, end=end, anchors=[], coverage=coverage)


def fact(start="1961", end="1967", *, kind="INTERVAL", object="Chief of Staff",
         polarity="AFFIRMED", source="p1"):
    return TemporalFact(source_id=source, subject="Carl Eric Almgren", relation="held_position",
                        object=object, kind=kind, start=start, end=end, polarity=polarity, quote=source)


@pytest.mark.parametrize(("constraint", "evidence", "expected"), [
    (query(), fact(), "MATCH"),
    (query(start="1967-12-31"), fact(), "UNKNOWN"),
    (query(coverage="FULL"), fact(), "UNKNOWN"),
    (query(coverage="FULL"), fact("1967", None, kind="POINT"), "MISMATCH"),
    (query(start="1970"), fact(), "MISMATCH"),
    (query(start="2015"), fact("2010", None), "UNKNOWN"),
    (query(start="2015"), fact("2018", None), "MISMATCH"),
    (query("BEFORE", "2000-03"), fact("2000-03-01", None, kind="POINT"), "MISMATCH"),
    (query("AFTER", "2000-03"), fact("2000-04-01", None, kind="POINT"), "MATCH"),
    (query("BETWEEN", "2000-03", "2000-05"), fact("2000-05", None, kind="POINT"), "MATCH"),
])
def test_temporal_windows(constraint, evidence, expected):
    assert classify(constraint, evidence) == expected


def grounded(f):
    return GroundedFact(f, Passage(f.source_id, "doc", "ctx", 0, f.quote, "hash", "idx", None))


def test_conflict_drops_only_the_disputed_answer():
    facts = [
        grounded(fact()),
        grounded(fact("1967-03-01", "1967-03-31", polarity="NEGATED", source="p2")),
        grounded(fact(object="Advisor", source="p3")),
        grounded(fact(object="Director", source="p4")),
    ]
    result = reason(query(), facts)
    assert result.answers == ["Advisor", "Director"]
    assert result.conflicts == ["Chief of Staff"]


def test_disjoint_claims_in_the_same_query_year_do_not_conflict():
    facts = [grounded(fact("1967-01-02", None, kind="POINT")), grounded(fact(
        "1967-12-31", None, kind="POINT", polarity="NEGATED", source="p2",
    ))]
    assert reason(query(), facts).answers == ["Chief of Staff"]


def test_answer_order_follows_evidence_rank_instead_of_spelling():
    facts = [grounded(fact(object="Treasurer")), grounded(fact(object="Advisor", source="p2"))]
    assert reason(query(), facts).answers == ["Treasurer", "Advisor"]


def test_whole_window_evidence_ranks_ahead_of_a_boundary_overlap():
    constraint = query("BETWEEN", "1966-02", "1967-02")
    facts = [grounded(fact(end="1966-03", object="Previous head")),
             grounded(fact(start="1965", end="1968", object="Head", source="p2"))]
    assert reason(constraint, facts).answers == ["Head", "Previous head"]


@pytest.mark.parametrize(("constraint", "evidence", "expected"), [
    (query(start="1967-12-31"), fact(), True),
    (query(start="1967-12-31"), fact("1967", None, kind="POINT"), True),
    (query(start="1967-12-31"), fact("1961", None), False),
    (query(start="1970"), fact(), False),
    (query(start="1967-12-31", coverage="FULL"), fact(), False),
    (query(start="1967-12-31"), fact(None, None, kind="UNKNOWN"), False),
])
def test_partial_time_only_relaxes_bounded_date_precision(constraint, evidence, expected):
    facts = [grounded(evidence)]
    assert not reason(constraint, facts).answers
    result = reason(constraint, facts, allow_partial_time=True)
    assert result.answers == ([evidence.object] if expected else [])
    assert result.tentative == expected


def test_precise_answer_takes_precedence_and_negation_blocks_tentative_answer():
    constraint = query(start="1967-12-31")
    possible = grounded(fact())
    precise = grounded(fact("1967-12-31", None, kind="POINT", object="Director", source="p2"))
    denied = grounded(fact("1967-12-31", None, kind="POINT", polarity="NEGATED", source="p3"))
    certain = reason(constraint, [possible, precise], allow_partial_time=True)
    assert certain.answers == ["Director"] and not certain.tentative
    disputed = reason(constraint, [possible, denied], allow_partial_time=True)
    assert not disputed.answers and disputed.conflicts == ["Chief of Staff"]
