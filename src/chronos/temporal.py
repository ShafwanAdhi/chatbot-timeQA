"""Dates and validated structured inference data."""

import calendar
import re
import unicodedata
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def contains_phrase(text: str, phrase: str) -> bool:
    words = normalize(phrase)
    return bool(words) and f" {words} " in f" {normalize(text)} "

MONTHS = {
    name.casefold(): month for group in (calendar.month_name, calendar.month_abbr)
    for month, name in enumerate(group) if month
}
MONTHS.update(dict(januari=1, februari=2, maret=3, mei=5, juni=6, juli=7,
                   agustus=8, agu=8, okt=10, oktober=10, nopember=11, desember=12, des=12, sept=9))
MONTH = "|".join(sorted(MONTHS, key=len, reverse=True))
DATE_TEXT = re.compile(
    rf"(?<!\w)(?:(?P<range_start>[0-9]{{4}})\s*[\u2013\u2014]\s*(?P<range_end>[0-9]{{2}})|"
    rf"\d{{4}}(?:-\d{{2}}(?:-\d{{2}})?)|"
    rf"(?:\d{{1,2}}\s+)?(?:{MONTH})\.?\s+(?:\d{{1,2}}(?:\s*,\s*|\s+))?\d{{4}}|\d{{4}})(?!\w)",
    re.IGNORECASE,
)


def date_bounds(value: str) -> tuple[int, int]:
    if not re.fullmatch(r"[0-9]{4}(?:-[0-9]{2}(?:-[0-9]{2})?)?", value):
        raise ValueError("use YYYY, YYYY-MM, or YYYY-MM-DD")
    parts = list(map(int, value.split("-")))
    first = date(*([*parts, 1, 1][:3]))
    if len(parts) == 1:
        last = date(parts[0], 12, 31)
    elif len(parts) == 2:
        last = date(parts[0], parts[1], calendar.monthrange(*parts)[1])
    else:
        last = first
    return first.toordinal(), last.toordinal()


def date_mentions(text: str):
    for match in DATE_TEXT.finditer(text):
        if match["range_start"]:
            first = int(match["range_start"])
            last = first // 100 * 100 + int(match["range_end"])
            if last < first:
                last += 100
            if 1 <= first <= last <= 9999:
                yield match["range_start"], *match.span("range_start")
                yield f"{last:04d}", *match.span("range_end")
            continue
        literal = match.group().casefold()
        parts = re.findall(r"\w+", literal)
        month = next((MONTHS[word] for word in parts if word in MONTHS), None)
        if month is not None:
            digits = [part for part in parts if part.isdecimal()]
            day = f"-{int(digits[0]):02d}" if len(digits) == 2 else ""
            literal = f"{digits[-1]}-{month:02d}{day}"
        try:
            date_bounds(literal)
        except ValueError:
            continue
        yield literal, match.start(), match.end()


def date_literals(text: str) -> set[str]:
    return {literal for literal, _, _ in date_mentions(text)}


class Structured(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class TemporalQuery(Structured):
    subject: str
    relation: str
    operator: Literal["AT", "BEFORE", "AFTER", "BETWEEN", "BETWEEN_EVENTS", "UNSPECIFIED"]
    start: str | None
    end: str | None
    anchors: list[str]
    coverage: Literal["ANY", "FULL"]

    @model_validator(mode="before")
    @classmethod
    def normalize_at_boundary(cls, data):
        if (isinstance(data, dict) and data.get("operator") == "AT"
                and isinstance(data.get("start"), str) and data.get("end") == data["start"]):
            return {**data, "end": None}
        return data

    @model_validator(mode="after")
    def check_query(self):
        if not self.relation.strip() or (not self.subject.strip() and self.operator != "UNSPECIFIED"):
            raise ValueError("missing subject or relation")
        for value in (self.start, self.end):
            if value is not None:
                date_bounds(value)
        if self.operator in ("AT", "BEFORE", "AFTER") and (self.start is None or self.end is not None):
            raise ValueError("operator requires only start")
        if self.operator == "BETWEEN" and (
            self.start is None or self.end is None or date_bounds(self.start)[0] > date_bounds(self.end)[1]
        ):
            raise ValueError("BETWEEN requires ordered boundaries")
        if self.operator in ("BETWEEN_EVENTS", "UNSPECIFIED") and (self.start or self.end):
            raise ValueError("unresolved operators have no dates")
        if self.operator == "BETWEEN_EVENTS" and not self.anchors:
            raise ValueError("event reference required")
        if self.operator not in ("BETWEEN_EVENTS", "UNSPECIFIED") and self.anchors:
            raise ValueError("absolute dates cannot replace unresolved anchors")
        return self
