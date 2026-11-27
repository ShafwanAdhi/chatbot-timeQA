"""Deterministic reasoning over inclusive date windows."""

from dataclasses import dataclass
from datetime import date
from typing import Literal

from chronos.extraction import GroundedFact, TemporalFact, relation_key
from chronos.temporal import TemporalQuery, date_bounds, normalize

MIN_DAY, MAX_DAY = date.min.toordinal(), date.max.toordinal()
Status = Literal["MATCH", "MISMATCH", "UNKNOWN"]


def _window(query: TemporalQuery) -> tuple[int, int] | None:
    if query.start is None:
        return None
    first, last = date_bounds(query.start)
    if query.operator == "BEFORE":
        return MIN_DAY, first - 1
    if query.operator == "AFTER":
        return last + 1, MAX_DAY
    if query.end is not None:
        return first, date_bounds(query.end)[1]
    return first, last


def _extrema(fact: TemporalFact) -> tuple[int, int, int, int]:
    start_min, start_max = date_bounds(fact.start) if fact.start else (MIN_DAY, MAX_DAY)
    if fact.kind == "POINT":
        return start_min, start_max, start_min, start_max
    end_min, end_max = date_bounds(fact.end) if fact.end else (MIN_DAY, MAX_DAY)
    # Discard endpoint choices that cannot form an ordered interval.
    return start_min, min(start_max, end_max), max(end_min, start_min), end_max


def classify(query: TemporalQuery, fact: TemporalFact) -> Status:
    window = _window(query)
    if window is None or fact.kind == "UNKNOWN":
        return "UNKNOWN"
    lo, hi = window
    if query.coverage == "FULL" and fact.kind == "POINT" and lo < hi:
        return "MISMATCH"
    s_min, s_max, e_min, e_max = _extrema(fact)
    cover_start, cover_end = (lo, hi) if query.coverage == "FULL" else (hi, lo)
    if lo > hi or s_min > cover_start or e_max < cover_end:
        return "MISMATCH"
    if s_max <= cover_start and e_min >= cover_end:
        return "MATCH"
    return "UNKNOWN"


def has_partial_time_match(query: TemporalQuery, fact: TemporalFact) -> bool:
    return (query.start is not None and query.coverage == "ANY" and fact.start is not None
            and (fact.kind == "POINT" or fact.end is not None) and classify(query, fact) == "UNKNOWN")


@dataclass(frozen=True)
class Reasoned:
    answers: list[str]
    evidence: list[GroundedFact]
    conflicts: list[str]
    tentative: bool = False


def reason(query: TemporalQuery, facts: list[GroundedFact], *, allow_partial_time: bool = False) -> Reasoned:
    strict = _reason(query, facts, partial=False)
    if strict.answers or not allow_partial_time:
        return strict
    partial = _reason(query, facts, partial=True)
    conflicts = list(dict.fromkeys(strict.conflicts + partial.conflicts))
    return Reasoned(partial.answers, partial.evidence, conflicts, tentative=bool(partial.answers))


def _reason(query: TemporalQuery, facts: list[GroundedFact], *, partial: bool) -> Reasoned:
    window = _window(query)
    if window is None:
        return Reasoned([], [], [])
    positive: dict[str, list[GroundedFact]] = {}
    negative: dict[str, list[GroundedFact]] = {}
    for grounded in facts:
        fact = grounded.fact
        if normalize(fact.subject) != normalize(query.subject) or (
            relation_key(fact.relation) != relation_key(query.relation)
        ):
            continue
        key = normalize(fact.object)
        matches = has_partial_time_match(query, fact) if partial else classify(query, fact) == "MATCH"
        if fact.polarity == "AFFIRMED" and matches:
            positive.setdefault(key, []).append(grounded)
        if fact.polarity == "NEGATED" and fact.kind != "UNKNOWN":
            negative.setdefault(key, []).append(grounded)

    answers, evidence, conflicts = [], [], []
    full = query.model_copy(update={"coverage": "FULL"}) if query.operator == "BETWEEN" else None
    whole_window = set()
    lo, hi = window
    for key, candidates in positive.items():
        answer = candidates[0].fact.object
        kept = []
        disputed = False
        for candidate in candidates:
            start, _, _, end = _extrema(candidate.fact)
            for other in negative.get(key, []):
                other_start, _, _, other_end = _extrema(other.fact)
                if max(lo, start, other_start) <= min(hi, end, other_end):
                    disputed = True
                    break
            else:
                kept.append(candidate)
        if disputed:
            conflicts.append(answer)
        if kept:
            answers.append(answer)
            evidence.extend(kept)
            if full is not None and any(classify(full, item.fact) == "MATCH" for item in kept):
                whole_window.add(answer)
    if whole_window:
        answers.sort(key=lambda answer: answer not in whole_window)
    return Reasoned(answers, evidence, conflicts)
