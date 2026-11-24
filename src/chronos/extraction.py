"""Extract candidate facts and keep only source-grounded evidence."""

import re
from dataclasses import dataclass
from typing import Literal
from urllib.parse import unquote

from pydantic import ValidationError, model_validator

from chronos.llm import Groq
from chronos.passages import Passage
from chronos.temporal import Structured, date_bounds, date_mentions, normalize

RELATIONS = {
    "held_position": "position_held", "position": "position_held",
    "works_for": "employer", "worked_for": "employer", "employed_by": "employer",
    "team_played_for": "played_for", "married_to": "spouse",
    "educated_at": "attended", "school_attended": "attended",
    "member_of_sports_team": "played_for", "political_party": "member_of_party",
    "party_member": "member_of_party", "owned_by": "owner", "owner_of": "owns",
}
RELATION_CUES = {
    "position_held": r"held the position of|held|served as|worked as|became|was elected(?: as)?|was appointed(?: as)?|was",
    "employer": r"worked for|works for|(?:was )?employed by|was an employee of",
    "played_for": r"played(?: on loan)? for|plays for|was loaned to|signed for|signed with|played with",
    "attended": r"attended|studied at|was educated at|graduated from|went to|interned at",
    "member_of_party": r"was a member of|joined|belonged to",
    "owner": r"was owned by|is owned by",
    "owns": r"owned|owns",
    "spouse": r"married|was married to",
    "named_after": r"was named after|is named after",
    "located_in": r"was located in|is located in|was in|is in",
}
CLAUSE_BREAK = re.compile(r";\s*|(?<=[.!?])\s+(?=[A-Z])")
NEGATION = re.compile(r"\b(?:not|never|no|neither)\b")


def relation_key(text: str) -> str:
    key = normalize(text).replace(" ", "_")
    return RELATIONS.get(key, key)


class CandidateFact(Structured):
    source_id: str
    subject: str
    relation: str
    object: str
    kind: Literal["POINT", "INTERVAL", "UNKNOWN"]
    start: str | None
    end: str | None
    polarity: Literal["AFFIRMED", "NEGATED"]
    quote: str


class TemporalFact(CandidateFact):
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
    facts: list[CandidateFact]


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
relation and each reported date. Copy the entire object phrase verbatim. For a position,
keep the job title and its qualifiers (e.g. "Director of the Institute", not "Institute").
Use the supplied source_id. Extract at most two well-supported facts per passage.
Return no facts if the passages lack supporting evidence."""


def _restore_quote(text: str, quote: str) -> str | None:
    words = quote.split()
    if not words:
        return None
    if quote in text:
        return quote
    match = re.search(r"\s+".join(map(re.escape, words)), text)
    return match.group() if match else None


def _grounds_time(fact: TemporalFact, clause: str) -> bool:
    mentions = list(date_mentions(clause))
    expected = [value for value in (fact.start, fact.end) if value is not None]
    if [value for value, _, _ in mentions] != expected:
        return False
    if not mentions:
        return True
    if len(mentions) == 1:
        _, start, _ = mentions[0]
        return re.search(r"\b(?:before|after|until|till)\s*$", clause[:start], re.I) is None
    _, start, first_end = mentions[0]
    _, second_start, _ = mentions[1]
    separator = clause[first_end:second_start].strip().casefold()
    return separator in {"to", "through", "-", "\u2013", "\u2014"} or (
        separator == "and" and re.search(r"\bbetween\s*$", clause[:start], re.I) is not None
    )


def _grounds_fact(fact: TemporalFact, quote: str, source: Passage) -> bool:
    subject, obj = normalize(fact.subject), normalize(fact.object)
    cue = RELATION_CUES.get(relation_key(fact.relation))
    if not subject or not obj or cue is None:
        return False
    page = unquote(source.document_id.removeprefix("wiki:"))
    article_name = normalize(re.sub(r"\s*\([^()]*\)$", "", page))
    alias = ""
    if subject == article_name and " " in subject:
        alias = rf"|^{re.escape(subject.rsplit(' ', 1)[1])}"
    pattern = re.compile(
        rf"(?:(?<!\w){re.escape(subject)}{alias}) (?P<qualifier>(?:\w+ ){{0,5}})"
        rf"(?:{cue}) (?P<after>(?:(?:not|never|no|neither) )?)(?:the |a |an )?{re.escape(obj)}(?!\w)"
    )
    for clause in CLAUSE_BREAK.split(quote):
        match = pattern.search(normalize(clause))
        if match is None or not _grounds_time(fact, clause):
            continue
        if bool(NEGATION.search(match["qualifier"] + match["after"])) == (fact.polarity == "NEGATED"):
            return True
    return False


def extract_facts(groq: Groq, passages: list[Passage], relation: str) -> list[GroundedFact]:
    sources = {p.passage_id: p for p in passages}
    batch = groq.structured(FactBatch, EXTRACTION_PROMPT, {
        "relation": relation_key(relation),
        "passages": [{"source_id": p.passage_id, "text": p.text} for p in passages],
    })
    result = []
    for candidate in batch.facts:
        try:
            fact = TemporalFact.model_validate(candidate.model_dump())
        except ValidationError:
            continue
        source = sources.get(fact.source_id)
        if source is None:
            continue
        quote = _restore_quote(source.text, fact.quote)
        if not quote or relation_key(fact.relation) != relation_key(relation) or not _grounds_fact(fact, quote, source):
            continue
        result.append(GroundedFact(fact.model_copy(update={"quote": quote}), source))
    return result
