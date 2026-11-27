"""Compose retrieval, extraction, and deterministic answers."""

from typing import Literal

from pydantic import BaseModel

from chronos.anchored import extract_anchored
from chronos.extraction import TemporalFact, extract_facts, relation_key, review_facts
from chronos.llm import Groq, direct_answer, parse_query
from chronos.reasoner import classify, reason
from chronos.retrieval import HybridRetriever
from chronos.temporal import normalize
from chronos.timeqa import SourceContext


class Evidence(BaseModel):
    answer: str
    passage_id: str
    source_url: str | None
    quote: str


class Answer(BaseModel):
    status: Literal["SUPPORTED", "INSUFFICIENT_EVIDENCE"]
    answer: str | None
    answers: list[str]
    retrieval_mode: Literal["corpus_rag", "closed_context"]
    evidence: list[Evidence]
    conflicts: list[str]


def ask(
    retriever: HybridRetriever, groq: Groq, question: str, top_k: int = 5,
    *, source: SourceContext | None = None, trace: dict | None = None,
    fact_strategy: Literal["legacy", "anchored", "scoped-time"] = "legacy",
) -> Answer:
    mode = "closed_context" if source is not None else "corpus_rag"
    query = parse_query(groq, question)
    if trace is not None:
        trace["query"] = query.model_dump()
    if query.operator in ("UNSPECIFIED", "BETWEEN_EVENTS"):
        return Answer(status="INSUFFICIENT_EVIDENCE", answer=None, answers=[],
                      retrieval_mode=mode, evidence=[], conflicts=[])
    hits = retriever.retrieve(question, top_k, source=source)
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
        facts = extract_facts(groq, passages, query.relation, subject=query.subject, window=window,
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
    if fact_strategy != "anchored" and passages and not result.answers:
        hint = (direct_answer(groq, question, passages) or "").strip()
        if trace is not None:
            trace["answer_hint"] = hint or None
        if normalize(hint):
            recovery, decisions = [], []
            recovered = extract_facts(
                groq, passages, query.relation, subject=query.subject, window=window,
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
    if trace is not None:
        trace["facts"] = [
            item.fact.model_dump() | {
                "direct": item.direct, "temporal_match": classify(query, item.fact),
                "subject_matches": normalize(query.subject) == normalize(item.fact.subject),
                "relation_matches": relation_key(query.relation) == relation_key(item.fact.relation),
            }
            for item in facts
        ]
        trace["conflicts"] = result.conflicts
    labels = {normalize(answer): answer for answer in result.answers}
    evidence = {
        (labels[normalize(item.fact.object)], item.passage.passage_id, item.passage.source_url, item.fact.quote)
        for item in result.evidence
    }
    return Answer(
        status="SUPPORTED" if result.answers else "INSUFFICIENT_EVIDENCE",
        answer="; ".join(result.answers) if result.answers else None,
        answers=result.answers,
        retrieval_mode=mode,
        evidence=[
            Evidence(answer=obj, passage_id=pid, source_url=url, quote=quote)
            for obj, pid, url, quote in sorted(evidence, key=lambda row: (row[0], row[1], row[3]))
        ],
        conflicts=result.conflicts,
    )
