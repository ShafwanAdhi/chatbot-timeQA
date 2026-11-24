"""Compose retrieval, extraction, and deterministic answers."""

from typing import Literal

from pydantic import BaseModel

from chronos.extraction import extract_facts, review_facts
from chronos.llm import Groq, parse_query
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
    facts = extract_facts(
        groq, [hit.passage for hit in hits], query.relation, subject=query.subject,
        window=query.model_dump(include={"operator", "start", "end"}), review=candidates,
    ) if hits else []
    if trace is not None:
        trace["direct_fact_count"] = len(facts)
        trace["review_candidate_count"] = len(candidates)
    ranks = {hit.passage.passage_id: rank for rank, hit in enumerate(hits)}
    facts.sort(key=lambda item: ranks[item.passage.passage_id])
    result = reason(query, facts)
    if not result.answers or any(item.fact.polarity == "NEGATED" for item in candidates):
        review = [
            item for item in candidates
            if normalize(item.fact.subject) == normalize(query.subject)
            and classify(query, item.fact) != "MISMATCH"
        ]
        facts.extend(review_facts(groq, review))
        facts.sort(key=lambda item: ranks[item.passage.passage_id])
        result = reason(query, facts)
    if trace is not None:
        trace["facts"] = [item.fact.model_dump() for item in facts]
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
