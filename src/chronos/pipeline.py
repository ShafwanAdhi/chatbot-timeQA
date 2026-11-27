"""Compose retrieval, extraction, and deterministic answers."""

import re
from typing import Literal

from pydantic import BaseModel

from chronos.anchored import extract_anchored
from chronos.extraction import (
    CLAUSE_BREAK, NEGATION, GroundedFact, TemporalFact, extract_facts, relation_key, review_facts,
)
from chronos.llm import DirectAnswer, Groq, ProviderError, direct_answer, parse_query
from chronos.passages import Passage
from chronos.reasoner import classify, has_partial_time_match, reason
from chronos.retrieval import Hit, HybridRetriever
from chronos.temporal import TemporalQuery, contains_phrase, normalize
from chronos.timeqa import SourceContext


class Evidence(BaseModel):
    answer: str
    passage_id: str
    source_url: str | None
    quote: str


class Answer(BaseModel):
    status: Literal["SUPPORTED", "TENTATIVE", "UNVERIFIED", "INSUFFICIENT_EVIDENCE"]
    answer: str | None
    answers: list[str]
    retrieval_mode: Literal["corpus_rag", "closed_context"]
    evidence: list[Evidence]
    conflicts: list[str]


def proposal_reference(hint: str, subject: str, passages: list[Passage]) -> Evidence | None:
    # ponytail: cite a source mention, with temporal support reserved for verified facts.
    references = (
        Evidence(answer=hint, passage_id=passage.passage_id, source_url=passage.source_url, quote=quote.strip())
        for passage in passages
        for quote in CLAUSE_BREAK.split(passage.text)
        if contains_phrase(quote, hint)
        and not NEGATION.search(re.sub(r"\bnot only\b", "", normalize(quote)))
    )
    return max(references, key=lambda item: contains_phrase(item.quote, subject), default=None)


def _history_facts(
    retriever: HybridRetriever, groq: Groq, question: str, query: TemporalQuery, hits: list[Hit],
    source: SourceContext | None, facts: list[GroundedFact], trace: dict | None,
) -> list[GroundedFact]:
    search = f"{query.subject.replace('_', ' ')} {relation_key(query.relation).replace('_', ' ')}"
    overlap = query.model_copy(update={"coverage": "ANY"})
    expansion = None
    # ponytail: one expansion and one retry. More hops need a separate cost and recall experiment.
    for attempt in range(2):
        decisions = [] if trace is not None else None
        claims = extract_anchored(groq, [hit.passage for hit in hits], question, query,
                                  trace=decisions, history=True)
        wanted = {normalize(item.fact.object) for item in claims
                  if item.fact.polarity == "AFFIRMED" and classify(query, item.fact) == "MATCH"}
        eligible = [
            item for item in claims if normalize(item.fact.object) in wanted and (
                classify(query, item.fact) == "MATCH" if item.fact.polarity == "AFFIRMED"
                else classify(overlap, item.fact) != "MISMATCH"
            )
        ]
        stage = None
        if trace is not None:
            stage = {"expansion": expansion, "passage_ids": [hit.passage.passage_id for hit in hits],
                     "candidate_decisions": decisions}
            trace.setdefault("relation_history", []).append(stage)
        verified = review_facts(groq, eligible, trace=stage)
        if reason(query, facts + verified).answers:
            return verified
        if attempt == 0:
            use_neighbors = any(item.fact.polarity == "AFFIRMED" and classify(query, item.fact) == "UNKNOWN"
                                for item in claims)
            expansion = "neighbors" if use_neighbors else "relation"
            expanded = retriever.expand_history(hits, None if use_neighbors else search, source=source)
            if use_neighbors and len(expanded) == len(hits):
                expansion = "relation"
                expanded = retriever.expand_history(hits, search, source=source)
            if len(expanded) == len(hits):
                break
            hits = expanded
    return []


def ask(
    retriever: HybridRetriever, groq: Groq, question: str, top_k: int = 5,
    *, source: SourceContext | None = None, trace: dict | None = None,
    fact_strategy: Literal["legacy", "anchored", "scoped-time"] = "legacy",
    allow_partial_time: bool = False,
    allow_unverified_answer: bool = False,
    relation_history: bool = False,
    extractor: Groq | None = None,
    baseline: DirectAnswer | None = None,
    ranked_hits: list[Hit] | None = None,
) -> Answer:
    mode = "closed_context" if source is not None else "corpus_rag"
    query = parse_query(groq, question)
    if trace is not None:
        trace["query"] = query.model_dump()
    if query.operator in ("UNSPECIFIED", "BETWEEN_EVENTS"):
        return Answer(status="INSUFFICIENT_EVIDENCE", answer=None, answers=[],
                      retrieval_mode=mode, evidence=[], conflicts=[])
    hits = retriever.retrieve(question, top_k, source=source)
    if ranked_hits is not None:
        ranked_hits.extend(hits)
    if trace is not None:
        trace["passages"] = [hit.passage.text for hit in hits]
    candidates = []
    decisions = [] if trace is not None else None
    if trace is not None:
        trace["candidate_decisions"] = decisions
    passages = [hit.passage for hit in hits]
    window = query.model_dump(include={"operator", "start", "end"})
    scoped_time = fact_strategy == "scoped-time"
    facts = []
    if hits and fact_strategy == "anchored":
        candidates = extract_anchored(groq, passages, question, query, trace=decisions)
        for record in decisions or []:
            if "fact" in record:
                record["temporal_match"] = classify(query, TemporalFact.model_validate(record["fact"]))
    elif hits:
        facts = extract_facts(extractor or groq, passages, query.relation, subject=query.subject, window=window,
                              review=candidates, trace=decisions, scoped_time=scoped_time)
    if trace is not None:
        trace["direct_fact_count"] = len(facts)
        trace["review_candidate_count"] = len(candidates)
    ranks = {hit.passage.passage_id: rank for rank, hit in enumerate(hits)}
    def priority(item):
        fact = item.fact
        precision = min((len(value) for value in (fact.start, fact.end) if value is not None), default=0)
        return ranks[item.passage.passage_id], not item.direct, -precision

    facts.sort(key=priority)
    result = reason(query, facts)
    existing = {normalize(obj) for obj in result.answers}
    relevant = [item for item in candidates
                if normalize(item.fact.subject) == normalize(query.subject)]
    prospective = existing | {
        normalize(item.fact.object) for item in relevant
        if item.fact.polarity == "AFFIRMED" and classify(query, item.fact) == "MATCH"
    }
    overlap_query = query.model_copy(update={"coverage": "ANY"})
    review = [
        item for item in relevant
        if (
            (item.fact.polarity == "AFFIRMED" and normalize(item.fact.object) not in existing
             and classify(query, item.fact) == "MATCH")
            or (item.fact.polarity == "NEGATED" and normalize(item.fact.object) in prospective
                and classify(overlap_query, item.fact) != "MISMATCH")
        )
    ]
    if review:
        approved = review_facts(groq, sorted(review, key=priority), trace=trace)
        facts.extend(approved)
        facts.sort(key=priority)
        result = reason(query, facts)
    if trace is not None:
        trace["answers_before_recovery"] = result.answers
    recovery, hint = [], ""
    if fact_strategy != "anchored" and passages and not result.answers:
        hint = ((baseline.answer if baseline is not None else direct_answer(groq, question, passages)) or "").strip()
        if trace is not None:
            trace["answer_hint"] = hint or None
        if normalize(hint):
            decisions = []
            recovered = extract_facts(
                extractor or groq, passages, query.relation, subject=query.subject, window=window,
                review=recovery, trace=decisions, answer_hint=hint, scoped_time=scoped_time,
            )
            facts.extend(item for item in recovered if normalize(item.fact.object) == normalize(hint))
            review = [
                item for item in recovery + candidates
                if normalize(item.fact.object) == normalize(hint)
                and normalize(item.fact.subject) == normalize(query.subject)
                and classify(overlap_query, item.fact) != "MISMATCH"
                and (item.fact.polarity == "NEGATED" or classify(query, item.fact) == "MATCH")
            ]
            recovery_trace = {"candidate_decisions": decisions} if trace is not None else None
            facts.extend(review_facts(groq, sorted(review, key=priority), trace=recovery_trace))
            facts.sort(key=priority)
            result = reason(query, facts)
            if trace is not None:
                trace["recovery"] = recovery_trace
    if allow_partial_time and trace is not None:
        trace["answers_before_partial_time"] = result.answers
    if allow_partial_time and not result.answers:
        uncertain = [
            item for item in candidates + recovery
            if normalize(item.fact.subject) == normalize(query.subject)
            and relation_key(item.fact.relation) == relation_key(query.relation)
        ]
        possible = {
            normalize(item.fact.object) for item in facts + uncertain
            if item.fact.polarity == "AFFIRMED" and has_partial_time_match(query, item.fact)
        }
        review = [
            item for item in uncertain
            if normalize(item.fact.object) in possible and (
                has_partial_time_match(query, item.fact) if item.fact.polarity == "AFFIRMED"
                else classify(overlap_query, item.fact) != "MISMATCH"
            )
        ]
        # ponytail: use the existing review budget, with conflicting evidence first.
        review.sort(key=lambda item: (item.fact.polarity != "NEGATED", priority(item)))
        partial_trace = {} if trace is not None else None
        facts.extend(review_facts(groq, review, trace=partial_trace))
        facts.sort(key=priority)
        result = reason(query, facts, allow_partial_time=True)
        if trace is not None:
            trace["partial_time_review"] = partial_trace
    status = ("TENTATIVE" if result.tentative else "SUPPORTED") if result.answers else "INSUFFICIENT_EVIDENCE"
    proposal = None
    if allow_unverified_answer:
        if trace is not None:
            trace["answers_before_unverified"] = result.answers
        if passages and not result.answers:
            if fact_strategy == "anchored":
                hint = (direct_answer(groq, question, passages) or "").strip()
                if trace is not None:
                    trace["answer_hint"] = hint or None
            key = normalize(hint)
            blocked = {normalize(conflict) for conflict in result.conflicts}
            blocked.update(
                normalize(item.fact.object) for item in facts
                if item.fact.polarity == "NEGATED"
                and normalize(item.fact.subject) == normalize(query.subject)
                and relation_key(item.fact.relation) == relation_key(query.relation)
                and classify(overlap_query, item.fact) != "MISMATCH"
                for item in facts
            )
            if key and key not in blocked:
                proposal = proposal_reference(hint, query.subject, passages)
                if proposal is None:
                    try:
                        label = (direct_answer(groq, question, passages, source_label_hint=hint) or "").strip()
                    except ProviderError as error:
                        if trace is not None:
                            trace["source_label_error"] = error.code
                    else:
                        if trace is not None:
                            trace["source_label"] = label or None
                        if normalize(label) not in blocked:
                            proposal = proposal_reference(label, query.subject, passages)
            if proposal is not None:
                status = "UNVERIFIED"
    if relation_history and hits and status != "SUPPORTED":
        if trace is not None:
            trace["answers_before_history"] = [proposal.answer] if proposal else result.answers
            trace["status_before_history"] = status
        verified = _history_facts(retriever, groq, question, query, hits, source, facts, trace)
        if verified:
            facts.extend(verified)
            result = reason(query, facts)
            status, proposal = "SUPPORTED", None
    if trace is not None:
        if allow_partial_time or allow_unverified_answer or relation_history:
            trace["answer_status"] = status
        trace["facts"] = [
            item.fact.model_dump() | {
                "direct": item.direct, "temporal_match": classify(query, item.fact),
                "subject_matches": normalize(query.subject) == normalize(item.fact.subject),
                "relation_matches": relation_key(query.relation) == relation_key(item.fact.relation),
            }
            for item in facts
        ]
        trace["conflicts"] = result.conflicts
    if proposal is not None:
        return Answer(status=status, answer=proposal.answer, answers=[proposal.answer],
                      retrieval_mode=mode, evidence=[proposal], conflicts=result.conflicts)
    labels = {normalize(answer): answer for answer in result.answers}
    evidence = {
        (labels[normalize(item.fact.object)], item.passage.passage_id, item.passage.source_url, item.fact.quote)
        for item in result.evidence
    }
    return Answer(
        status=status,
        answer="; ".join(result.answers) if result.answers else None,
        answers=result.answers,
        retrieval_mode=mode,
        evidence=[
            Evidence(answer=obj, passage_id=pid, source_url=url, quote=quote)
            for obj, pid, url, quote in sorted(evidence, key=lambda row: (row[0], row[1], row[3]))
        ],
        conflicts=result.conflicts,
    )
