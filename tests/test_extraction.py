import httpx
import pytest

from chronos.extraction import CLAUSE_BREAK, extract_facts, review_facts
from chronos.llm import Groq
from chronos.passages import Passage
from chronos.temporal import date_mentions
from test_llm import completion


@pytest.mark.parametrize(("previous", "named_date", "eligible"), [
    ("Alice was elected to the council at the inaugural session on 25 October 2017.", "2017-10-25", True),
    ("Alice was elected at the 2016 session on 25 October 2017.", "2017-10-25", False),
    ("Alice attended the session and resigned on 25 October 2017.", "2017-10-25", False),
    ("Alice was elected to the council at the inaugural session on 25 October 2017.", "2017-10", False),
])
def test_same_session_appointment_uses_only_the_preceding_session_date(previous, named_date, eligible):
    clause = "In the same session, she succeeded Ben to become the chair."
    text = f"{previous} {clause}"
    passage = Passage("p", "d", "c", 0, text, "hash", "idx", None)
    fact = dict(source_id="1.2", subject="Alice", relation="position_held", object="chair",
                kind="POINT", start=named_date, end=None, polarity="AFFIRMED", quote=clause)
    waiting = []
    with httpx.Client(transport=httpx.MockTransport(lambda _: completion({"facts": [fact]}))) as client:
        assert extract_facts(Groq("key", client), [passage], "position_held", review=waiting) == []
    assert [item.fact.quote for item in waiting] == ([text] if eligible else [])
    if eligible:
        assert waiting[0].anchors["start"]["text"] == "25 October 2017"


@pytest.mark.parametrize(("text", "quote", "source_id", "relation", "obj", "start", "end", "expected"), [
    ("In 1991 he was appointed for two years as guest-professor at University of Applied Arts Vienna.",
     None, "1", "employer", "University of Applied Arts Vienna", "1991", "1993", ("POINT", "1991", None)),
    ("In 1905 Alice moved to London. In 1910 Alice held office as MP for Preston from 1910 to 1922.",
     "In 1910 Alice held office as MP for Preston from 1910 to 1922.", "1.2", "position_held",
     "MP for Preston", "1910", None, ("INTERVAL", "1910", "1922")),
    ("Alice served as Mayor between January 2001 and March 2004, after an election in 2000.",
     None, "1", "position_held", "Mayor", "2000", "2004-03", ("INTERVAL", "2001-01", "2004-03")),
    ("On 30 December 2010, Alice returned home. Two days later, Alice played for AIK.",
     "Two days later, Alice played for AIK.", "1.2", "played_for", "AIK", "2011-01-01", None,
     ("POINT", "2011-01-01", None)),
    ("Alice returned on 30 January 2011. 2 days later, Alice played for AIK.",
     None, "1", "played_for", "AIK", "2011-02-01", None, ("POINT", "2011-02-01", None)),
    ("Alice returned in January 2011. Two days later, Alice played for AIK.",
     None, "1.1", "played_for", "AIK", "2011-02-01", None, None),
    ("Alice left on 28 January 2011 and returned on 30 January 2011. Two days later, Alice played for AIK.",
     None, "1.1", "played_for", "AIK", "2011-02-01", None, None),
    ("Alice played for Ajax on 30 January 2011. Two days later, Alice signed a contract with AIK.",
     None, "1.1", "played_for", "AIK", "2011-02-01", None, None),
    ("After the CMR dissolved in 1947, Helen Brownson became secretary for the SCTI.",
     None, "1", "employer", "SCTI", "1947", None, None),
    ("In 2000, Mato transferred to Osijek for which he played until 2002.",
     None, "1", "played_for", "Osijek", "2000", "2002", None),
])
def test_scoped_time_requires_attested_boundaries(text, quote, source_id, relation, obj, start, end, expected):
    passage = Passage("p", "d", "c", 0, text, "hash", "idx", None)
    raw = dict(source_id=source_id, subject="Alice", object=obj, relation=relation,
               kind="POINT" if "days later" in text else "INTERVAL",
               start=start, end=end, polarity="AFFIRMED", quote=quote or text)
    waiting, trace = [], []
    with httpx.Client(transport=httpx.MockTransport(lambda _: completion({"facts": [raw]}))) as client:
        groq = Groq("key", client)
        assert not extract_facts(groq, [passage], relation, review=waiting, trace=trace, scoped_time=True)
    if expected is None:
        assert not waiting
        return
    entry, = waiting
    assert (entry.fact.kind, entry.fact.start, entry.fact.end) == expected
    assert entry.fact.quote in text
    assert trace[0]["scoped_time"]["anchors"] == entry.anchors
    for anchor in entry.anchors.values():
        if "offset" in anchor:
            assert entry.fact.quote[anchor["offset"]:].startswith(anchor["text"])


@pytest.mark.parametrize(("second", "year", "eligible"), [
    ("AIK won the match and Alice was named player of the match.", "2011", True),
    ("AIK won a different match in 2012.", "2011", False),
    ("AIK won the match and Alice was named player of the match.", "2011-02", False),
    ("AIK denied that Alice played in the match.", "2011", False),
])
def test_adjacent_match_evidence_requires_linked_date_and_verifier(second, year, eligible):
    first = "Alice was selected to play in the first home game of the 2011 season."
    quote = f"{first} {second}"
    passage = Passage("p", "d", "c", 0, quote, "hash", "idx", None)
    candidate = dict(source_id="1.1", subject="Alice", relation="played_for", object="AIK",
                     kind="POINT", start=year, end=None, polarity="AFFIRMED", quote=quote)
    waiting = []
    with httpx.Client(transport=httpx.MockTransport(
        lambda _: completion({"facts": [candidate]})
    )) as client:
        assert extract_facts(Groq("key", client), [passage], "played_for", review=waiting) == []
    assert [item.fact.quote for item in waiting] == ([quote] if eligible else [])


def test_verifier_rejection_blocks_date_from_another_match():
    quote = "Alice scored in a match in 2011. AIK won a different match."
    passage = Passage("p", "d", "c", 0, quote, "hash", "idx", None)
    raw = dict(source_id="1.1", subject="Alice", relation="played_for", object="AIK",
               kind="POINT", start="2011", end=None, polarity="AFFIRMED", quote=quote)
    replies = iter([completion({"facts": [raw]}),
                    completion({"supported": [1], "rejected": [{"id": 1, "reason": "relation"}]})])
    with httpx.Client(transport=httpx.MockTransport(lambda _: next(replies))) as client:
        groq = Groq("key", client)
        waiting, trace = [], {}
        assert extract_facts(groq, [passage], "played_for", review=waiting) == []
        assert len(waiting) == 1
        assert review_facts(groq, waiting, trace=trace) == []
        assert trace["review"][0]["reason"] == "relation"


@pytest.mark.parametrize("name", ["Jerre S. Williams", "Jerre S . Williams"])
def test_chair_entries_keep_initials_and_separate_neighbors(name):
    entry = f"{name} ( 1968\u20131970 )"
    assert CLAUSE_BREAK.split(f"Chairmen . - {entry} - Roger C . Cramton ( 1970 ) . Next sentence.") == [
        "Chairmen .", entry, "Roger C . Cramton ( 1970 ) .", "Next sentence.",
    ]


def test_tokenized_comma_preserves_day_and_source_offsets():
    text = "The hearing started on March 24 , 2014 ."
    value, start, end = next(date_mentions(text))
    assert (value, text[start:end]) == ("2014-03-24", "March 24 , 2014")
    assert list(date_mentions("February 30 , 2014")) == []


@pytest.mark.parametrize(("text", "obj", "relation", "start", "end", "eligible"), [
    ("He served as a judge of High Court of Tuvalu from February 2014 and March 2015.",
     "judge of High Court of Tuvalu", "position_held", "2014-02", "2015-03", True),
    ("He served as a judge of High Court of Tuvalu in February 2014 and March 2015.",
     "judge of High Court of Tuvalu", "position_held", "2014-02", "2015-03", False),
    ("He was the Comoros first choice goalkeeper throughout 2017, making five appearances.",
     "Comoros", "played_for", "2017-01-01", "2017-12-31", True),
    ("He was the Comoros first choice goalkeeper in 2017, making five appearances.",
     "Comoros", "played_for", "2017-01-01", "2017-12-31", False),
    ("He played for Comoros, whose coach retired after working throughout 2017.",
     "Comoros", "played_for", "2017-01-01", "2017-12-31", False),
])
def test_explicit_span_cues_preserve_time_and_relation(text, obj, relation, start, end, eligible):
    passage = Passage("p", "d", "c", 0, text, "hash", "idx", None)
    raw = dict(source_id="1", subject="Alice", object=obj, relation=relation, kind="INTERVAL",
               start=start, end=end, polarity="AFFIRMED", quote=text)
    waiting = []
    with httpx.Client(transport=httpx.MockTransport(lambda _: completion({"facts": [raw]}))) as client:
        assert not extract_facts(Groq("key", client), [passage], relation, review=waiting)
    assert [item.fact.quote for item in waiting] == ([text] if eligible else [])


@pytest.mark.parametrize(("quote", "relation", "obj", "start", "end", "expected"), [
    ("He served as a judge of High Court of Tuvalu from February 2014 and March 2015.",
     "position_held", "High Court of Tuvalu", "2014-02", "2015-03", "judge of High Court of Tuvalu"),
    ("He returned to Sillery, and was in charge of that mission centre for eight years (1642\u201349).",
     "worked_in", "Sillery mission centre", "1642", "1649", "Sillery"),
    ("He returned to Sillery, and his colleague was in charge of that mission centre (1642\u201349).",
     "worked_in", "Sillery mission centre", "1642", "1649", None),
])
def test_source_can_restore_a_candidate_label_for_review(quote, relation, obj, start, end, expected):
    passage = Passage("p", "d", "c", 0, quote, "hash", "idx", None)
    raw = dict(source_id="1", subject="Alice", object=obj, relation=relation, kind="INTERVAL",
               start=start, end=end, polarity="AFFIRMED", quote=quote)
    waiting = []
    with httpx.Client(transport=httpx.MockTransport(lambda _: completion({"facts": [raw]}))) as client:
        assert not extract_facts(Groq("key", client), [passage], relation, review=waiting)
    assert [item.fact.object for item in waiting] == ([expected] if expected else [])


@pytest.mark.parametrize(("text", "quote", "obj", "accepted"), [
    ("Schmid was awarded the International Master title in 1951 , and the Grandmaster title in 1959 .",
     "Schmid was awarded the International Master title in 1951 , and the Grandmaster title in 1959 .",
     "Grandmaster", True),
    ("Schmid was awarded the International Master title in 1951 , and the Grandmaster title in 1959 .",
     "Schmid was awarded the International Master title in 1951 , and the Grandmaster title in 1959 .",
     "International Master", False),
    ("The board denied that Schmid was awarded the Grandmaster title in 1959.",
     "Schmid was awarded the Grandmaster title in 1959.", "Grandmaster", False),
])
def test_coordinated_dates_must_support_the_same_object(text, quote, obj, accepted):
    passage = Passage("p", "wiki:Schmid", "c", 0, text, "hash", "idx", None)
    raw = dict(source_id="1", subject="Schmid", object=obj, relation="chess_title", kind="POINT",
               start="1959", end=None, polarity="AFFIRMED", quote=quote)
    waiting = []
    with httpx.Client(transport=httpx.MockTransport(lambda _: completion({"facts": [raw]}))) as client:
        facts = extract_facts(Groq("key", client), [passage], "chess_title", review=waiting)
    assert facts == []
    assert [claim.fact.quote for claim in waiting] == ([text] if accepted else [])


def test_dated_office_in_an_affirmative_relative_clause_reaches_review():
    quote = "Minister for Industry and Energy from March 1982 to December 1982"
    text = f"Albert Reynolds was a politician who served as Taoiseach from 1992 to 1994 , {quote} ."
    passage = Passage("p", "wiki:Albert_Reynolds", "c", 0, text, "hash", "idx", None)
    raw = dict(source_id="1", subject="Albert Reynolds", object="Minister for Industry and Energy",
               relation="position_held", kind="INTERVAL", start="1982-03", end="1982-12",
               polarity="AFFIRMED", quote=quote)
    waiting = []
    with httpx.Client(transport=httpx.MockTransport(lambda _: completion({"facts": [raw]}))) as client:
        extract_facts(Groq("key", client), [passage], "position_held", review=waiting)
    assert [claim.fact.quote for claim in waiting] == [quote]


def test_grounding_restores_exact_text_and_rejects_invented_evidence():
    text = "Carl Eric Almgren\n served as Chief of the Defence Staff from 1961 to 1967."
    passage = Passage("p1", "d", "context", 0, text, "hash", "idx", None)
    raw = {
        "source_id": "1", "subject": "Carl Eric Almgren", "relation": "position_held",
        "object": "Chief of the Defence Staff", "kind": "INTERVAL",
        "start": "1961", "end": "1967", "polarity": "AFFIRMED", "quote": " ".join(text.split()),
    }
    outputs = {"facts": [
        raw | {"kind": "POINT"},
        raw, raw | {"source_id": "missing"}, raw | {"end": "1969"},
        raw | {"object": "Chief of the Army"}, raw | {"quote": "He became Chief in 1961."},
    ]}
    with httpx.Client(transport=httpx.MockTransport(lambda _: completion(outputs))) as client:
        result = extract_facts(Groq("key", client), [passage], "position_held")
    assert len(result) == 1
    assert result[0].fact.quote == text
    assert result[0].passage is passage


def test_exact_names_and_dates_cannot_turn_visits_or_denials_into_employment():
    texts = [
        "Alice visited Acme in 2001.", "Alice never worked for Acme in 2001.",
        "Alice met Bob who worked for Acme in 2001.",
        "Alice worked for Acme, which was founded in 2001.",
        "Alice denied she worked for Acme in 2001.",
        "Alice worked for Acme in 2001.",
    ]
    passages = [Passage(str(i), "d", "c", i, text, "hash", "idx", None)
                for i, text in enumerate(texts)]
    raw = {
        "subject": "Alice", "object": "Acme", "relation": "employer",
        "kind": "POINT", "start": "2001", "end": None, "polarity": "AFFIRMED",
    }
    outputs = {"facts": [raw | {"source_id": str(i), "quote": p.text} for i, p in enumerate(passages, 1)]}
    with httpx.Client(transport=httpx.MockTransport(lambda _: completion(outputs))) as client:
        result = extract_facts(Groq("key", client), passages, "employer")
    assert [item.fact.quote for item in result] == [texts[-1]]


def test_span_ids_recover_a_pronoun_with_one_named_antecedent():
    previous = "Paul Ribeyre returned home."
    sentence = "He was appointed mayor of Vals-les-Bains on 18 July 1943."
    passage = Passage("p", "wiki:Paul_Ribeyre", "c", 0, f"{previous} {sentence}", "hash", "idx", None)
    raw = {
        "source_id": "1.2", "subject": "Paul Ribeyre", "object": "mayor of Vals-les-Bains",
        "relation": "position_held", "kind": "POINT", "start": "1943-07-18",
        "end": None, "polarity": "AFFIRMED", "quote": sentence,
    }
    with httpx.Client(transport=httpx.MockTransport(lambda _: completion({"facts": [raw]}))) as client:
        trace = []
        hit, = extract_facts(Groq("key", client), [passage], "position_held", trace=trace)
    assert hit.fact.quote == f"{previous} {sentence}"
    assert hit.fact.source_id == "p"
    assert trace[0]["decision"] == "direct"


def test_a_competing_antecedent_blocks_direct_pronoun_grounding():
    text = "Alice was Bob's assistant. He worked for Acme in 2001."
    passage = Passage("p", "wiki:Alice", "c", 0, text, "hash", "idx", None)
    raw = {
        "source_id": "1.2", "subject": "Alice", "object": "Acme", "relation": "employer",
        "kind": "POINT", "start": "2001", "end": None, "polarity": "AFFIRMED",
        "quote": "He worked for Acme in 2001.",
    }
    with httpx.Client(transport=httpx.MockTransport(lambda _: completion({"facts": [raw]}))) as client:
        assert extract_facts(Groq("key", client), [passage], "employer") == []


@pytest.mark.parametrize("text", [
    "Alice worked for Acme in 2001 and 2005.",
    "Alice worked for Acme from 2001 until 2005.",
])
def test_ambiguous_boundary_does_not_prove_an_inclusive_interval(text):
    passage = Passage("p", "d", "c", 0, text, "hash", "idx", None)
    raw = {
        "source_id": "1", "subject": "Alice", "object": "Acme", "relation": "employer",
        "kind": "INTERVAL", "start": "2001", "end": "2005", "polarity": "AFFIRMED",
        "quote": text,
    }
    with httpx.Client(transport=httpx.MockTransport(lambda _: completion({"facts": [raw]}))) as client:
        assert extract_facts(Groq("key", client), [passage], "employer") == []


def test_held_the_position_of_grounds_a_named_role():
    text = "Firuz Bey held the position of Sanjak-bey of the Sanjak of Scutari from 1496 to 1502"
    passage = Passage("p", "d", "c", 0, text, "hash", "idx", None)
    raw = {
        "source_id": "1", "subject": "Firuz Bey", "object": "Sanjak-bey of the Sanjak of Scutari",
        "relation": "position_held", "kind": "INTERVAL", "start": "1496", "end": "1502",
        "polarity": "AFFIRMED", "quote": text,
    }
    with httpx.Client(transport=httpx.MockTransport(lambda _: completion({"facts": [raw]}))) as client:
        hit, = extract_facts(Groq("key", client), [passage], "position_held")
    assert hit.fact.quote == text


@pytest.mark.parametrize(("relation", "title", "quote", "obj"), [
    ("attended", "May Edward Chinn", "Chinn studied at Columbia University from 1930 to 1933.",
     "Columbia University"),
    ("played_for", "Dani Abalo", "Abalo played on loan for Sivasspor from 1930 to 1933.", "Sivasspor"),
    ("position_held", "Paul Ribeyre", "Ribeyre was appointed mayor of Vals-les-Bains from 1930 to 1933.",
     "mayor of Vals-les-Bains"),
    ("position_held", "Paul Ribeyre", "Ribeyre was Minister of Health in 1930\u201333.",
     "Minister of Health"),
])
def test_explicit_relation_with_article_subject_surname(relation, title, quote, obj):
    page = title.replace(" ", "_")
    text = f"{title} was born in Europe.\n{quote}"
    passage = Passage("p", f"wiki:{page}", "c", 0, text, "hash", "idx", None)
    raw = {
        "source_id": "1.2", "subject": title, "object": obj, "relation": relation,
        "kind": "INTERVAL", "start": "1930", "end": "1933", "polarity": "AFFIRMED", "quote": quote,
    }
    with httpx.Client(transport=httpx.MockTransport(lambda _: completion({"facts": [raw]}))) as client:
        hit, = extract_facts(Groq("key", client), [passage], relation)
        assert hit.fact.quote == quote


def test_review_preserves_quote_and_cannot_reinstate_missing_dates():
    quote = "Alice joined the faculty of Acme in 2001."
    passage = Passage("p", "d", "c", 0, quote, "hash", "idx", None)
    raw = {
        "source_id": "1", "subject": "Alice", "object": "Acme", "relation": "employer",
        "kind": "POINT", "start": "2001", "end": None, "polarity": "AFFIRMED", "quote": quote,
    }
    replies = iter([completion({"facts": [raw, raw | {"start": "2002"}]}),
                    completion({"supported": [1, 2], "rejected": []})])
    with httpx.Client(transport=httpx.MockTransport(lambda _: next(replies))) as client:
        groq = Groq("key", client)
        candidates = []
        assert extract_facts(groq, [passage], "employer", review=candidates) == []
        trace = {}
        hit, = review_facts(groq, candidates, trace=trace)
        assert hit.fact.quote == quote and hit.fact.start == "2001"
        assert trace["review"][0]["reason"] == "supported"


def test_quote_restores_punctuation_spacing_without_accepting_changed_words():
    text = "Alice served as MP ( North ) from 2001 - 2005 ."
    passage = Passage("p", "d", "c", 0, text, "hash", "idx", None)
    raw = {
        "source_id": "1", "subject": "Alice", "object": "MP (North)", "relation": "position_held",
        "kind": "INTERVAL", "start": "2001", "end": "2005", "polarity": "AFFIRMED",
        "quote": "Alice served as MP (North) from 2001-2005.",
    }
    outputs = {"facts": [raw, raw | {"quote": raw["quote"].replace("North", "South")}]}
    with httpx.Client(transport=httpx.MockTransport(lambda _: completion(outputs))) as client:
        hit, = extract_facts(Groq("key", client), [passage], "position_held")
        assert hit.fact.quote == text


def test_wire_source_id_maps_back_to_corpus_passage():
    text = "Alice worked for Acme in 2001."
    passage = Passage("a" * 64, "d", "c", 0, text, "hash", "idx", None)
    raw = {
        "source_id": "1", "subject": "Alice", "object": "Acme", "relation": "employer",
        "kind": "POINT", "start": "2001", "end": None, "polarity": "AFFIRMED", "quote": text,
    }
    with httpx.Client(transport=httpx.MockTransport(lambda _: completion({"facts": [raw]}))) as client:
        hit, = extract_facts(Groq("key", client), [passage], "employer")
    assert hit.fact.source_id == passage.passage_id
