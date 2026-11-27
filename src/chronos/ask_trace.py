"""Public projection of one online pipeline run."""

from dataclasses import asdict
from typing import Literal

from pydantic import BaseModel

from chronos.extraction import CandidateFact, TemporalFact
from chronos.pipeline import Answer
from chronos.retrieval import Hit
from chronos.temporal import TemporalQuery


class RetrievedPassage(BaseModel):
    rank: int
    passage_id: str
    source_url: str | None
    text: str
    bm25_rank: int | None
    dense_rank: int | None
    rrf_score: float


class ExtractionDecision(BaseModel):
    candidate: CandidateFact
    passage_id: str | None = None
    decision: str
    resolved_object: str | None = None


class ReviewDecision(BaseModel):
    fact: TemporalFact
    approved: bool
    reason: str


class ReasonedFact(TemporalFact):
    direct: bool
    temporal_match: Literal["MATCH", "MISMATCH", "UNKNOWN"]
    subject_matches: bool
    relation_matches: bool


class ReasoningTrace(BaseModel):
    facts: list[ReasonedFact]
    before_recovery: list[str]
    after_recovery: list[str]
    conflicts: list[str]
    recovery_attempted: bool
    answer_hint: str | None
    recovery_extraction: list[ExtractionDecision]
    partial_time_attempted: bool
    before_unverified: list[str] | None
    source_label: str | None
    source_label_error: str | None


class AskTrace(BaseModel):
    query: TemporalQuery
    retrieval: list[RetrievedPassage] | None
    extraction: list[ExtractionDecision] | None
    verification: dict[Literal["initial", "recovery", "partial_time"], list[ReviewDecision]]
    reasoning: ReasoningTrace | None


class TracedAnswer(BaseModel):
    result: Answer
    trace: AskTrace


def project_trace(result: Answer, trace: dict, hits: list[Hit]) -> AskTrace:
    recovery = trace.get("recovery", {})
    reviews = {
        "initial": trace.get("review"),
        "recovery": recovery.get("review"),
        "partial_time": trace.get("partial_time_review", {}).get("review"),
    }
    return AskTrace(
        query=TemporalQuery.model_validate(trace["query"]),
        retrieval=[RetrievedPassage(
            **asdict(hit.rank), rank=i, source_url=hit.passage.source_url, text=hit.passage.text,
        ) for i, hit in enumerate(hits, 1)] if "passages" in trace else None,
        extraction=[ExtractionDecision.model_validate(item) for item in trace["candidate_decisions"]] if hits else None,
        verification={stage: [ReviewDecision.model_validate(row) for row in rows]
                      for stage, rows in reviews.items() if rows},
        reasoning=ReasoningTrace(
            facts=[ReasonedFact.model_validate(row) for row in trace["facts"]],
            before_recovery=trace["answers_before_recovery"],
            after_recovery=trace.get("answers_before_partial_time",
                                     trace.get("answers_before_unverified", result.answers)),
            conflicts=result.conflicts, recovery_attempted="answer_hint" in trace,
            answer_hint=trace.get("answer_hint"),
            recovery_extraction=[ExtractionDecision.model_validate(row)
                                 for row in recovery.get("candidate_decisions", [])],
            partial_time_attempted="partial_time_review" in trace,
            before_unverified=trace.get("answers_before_unverified"),
            source_label=trace.get("source_label"), source_label_error=trace.get("source_label_error"),
        ) if "facts" in trace else None,
    )
