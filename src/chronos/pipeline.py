"""Compose retrieval, extraction, and deterministic answers."""

from typing import Literal

from pydantic import BaseModel

from chronos.extraction import extract_facts
from chronos.llm import Groq, parse_query
from chronos.reasoner import reason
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
    facts = extract_facts(groq, [hit.passage for hit in hits], query.relation) if hits else []
    if trace is not None:
        trace["facts"] = [item.fact.model_dump() for item in facts]
    result = reason(query, facts)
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
