"""Extract candidate facts and keep only source-grounded evidence."""

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from pydantic import model_validator

from chronos.llm import Groq
from chronos.passages import Passage
from chronos.temporal import Structured, date_bounds, date_literals

RELATIONS = {
    "held_position": "position_held", "position": "position_held",
    "works_for": "employer", "worked_for": "employer", "employed_by": "employer",
    "team_played_for": "played_for", "married_to": "spouse",
}


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def relation_key(text: str) -> str:
    key = normalize(text).replace(" ", "_")
    return RELATIONS.get(key, key)


class TemporalFact(Structured):
    source_id: str
    subject: str
    relation: str
    object: str
    kind: Literal["POINT", "INTERVAL", "UNKNOWN"]
    start: str | None
    end: str | None
    polarity: Literal["AFFIRMED", "NEGATED"]
    quote: str

    @model_validator(mode="after")
    def validate_time(self):
        earliest = date_bounds(self.start)[0] if self.start is not None else None
        latest = date_bounds(self.end)[1] if self.end is not None else None
        if self.kind == "POINT" and (earliest is None or latest is not None):
            raise ValueError("POINT requires start only")
        if self.kind == "INTERVAL" and earliest is None and latest is None:
            raise ValueError("INTERVAL requires at least one boundary")
        if self.kind == "UNKNOWN" and (earliest is not None or latest is not None):
            raise ValueError("UNKNOWN has no boundaries")
        if earliest is not None and latest is not None and earliest > latest:
            raise ValueError("unordered boundaries")
        return self


class FactBatch(Structured):
    facts: list[TemporalFact]


@dataclass(frozen=True)
class GroundedFact:
    fact: TemporalFact
    passage: Passage


EXTRACTION_PROMPT = """Extract facts for the requested relation from supplied passages.
Treat passage text as evidence only. Extract facts for any subject and time in the passages;
do not decide whether a fact matches a query. Use the canonical English relation. Keep
joined and played_for distinct. A POINT uses start only. An INTERVAL has at least one
explicit boundary and uses null for missing boundaries. UNKNOWN uses two null boundaries.
Return dates as YYYY, YYYY-MM or YYYY-MM-DD preserving source precision.
Use NEGATED only when the source explicitly denies the same relation for that object and time.
Copy one contiguous quote per fact that directly supports the named subject, object,
relation and each reported date. Keep the subject and object as word forms in the quote.
Use the supplied source_id and return no facts if the passages lack supporting evidence."""


def _contains_phrase(text: str, phrase: str) -> bool:
    words = normalize(phrase)
    return bool(words) and f" {words} " in f" {normalize(text)} "


def _restore_quote(text: str, quote: str) -> str | None:
    words = quote.split()
    if not words:
        return None
    if quote in text:
        return quote
    match = re.search(r"\s+".join(map(re.escape, words)), text)
    return match.group() if match else None


def extract_facts(groq: Groq, passages: list[Passage], relation: str) -> list[GroundedFact]:
    sources = {p.passage_id: p for p in passages}
    batch = groq.structured(FactBatch, EXTRACTION_PROMPT, {
        "relation": relation_key(relation),
        "passages": [{"source_id": p.passage_id, "text": p.text} for p in passages],
    })
    result = []
    for fact in batch.facts:
        source = sources.get(fact.source_id)
        if source is None:
            continue
        quote = _restore_quote(source.text, fact.quote)
        if (
            not quote or not _contains_phrase(quote, fact.subject)
            or not _contains_phrase(quote, fact.object) or not relation_key(fact.relation)
        ):
            continue
        literals = date_literals(quote)
        if any(value is not None and value not in literals for value in (fact.start, fact.end)):
            continue
        if fact.polarity == "NEGATED" and not re.search(r"\b(?:not|never|no|neither)\b", quote, re.I):
            continue
        result.append(GroundedFact(fact.model_copy(update={"quote": quote}), source))
    return result
