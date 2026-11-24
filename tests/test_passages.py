import re

from chronos.passages import Chunker, closed_context, documents
from chronos.timeqa import SourceContext


def word_tokenizer(text, **options):
    offsets = [match.span() for match in re.finditer(r"\S+", text)]
    return {"offset_mapping": offsets, "input_ids": list(range(len(offsets)))}


def test_versions_and_provenance_are_stable():
    train = SourceContext("/wiki/Ian_Gibson#P39#0", "train", "easy", "Original\ntext.")
    test = SourceContext("/wiki/Ian_Gibson#P39#4", "test", "hard", "Original\ntext.")
    updated = SourceContext(test.source_idx, "test", "hard", "Changed text.")
    result = documents([train, test, updated])
    assert result == documents([updated, test, train])
    assert len(result) == 2
    original = next(document for document in result if document.text == "Original\ntext.")
    assert len(original.origins) == 2
    assert original.source_url == "https://en.wikipedia.org/wiki/Ian_Gibson"
    assert len({document.document_id for document in result}) == 1
    assert len({document.context_hash for document in result}) == 2
    chunker = Chunker(word_tokenizer)
    assert len({chunker.split(document)[0].passage_id for document in result}) == 2


def test_chunks_preserve_unicode_and_overlap_without_exceeding_budget():
    words = ["Éire"] + [f"word{index}" for index in range(659)]
    text = "  ".join(words)
    document, = documents([SourceContext("fallback", "dev", "easy", text)])
    chunker = Chunker(word_tokenizer)
    chunks = chunker.split(document)
    assert [len(chunk.text.split()) for chunk in chunks] == [256, 256, 244]
    assert chunks[0].text.split()[-48:] == chunks[1].text.split()[:48]
    assert chunks[-1].text.endswith("word658")
    assert all(chunk.text in text for chunk in chunks)
    assert chunks == chunker.split(document)


def test_wikipedia_subpage_title_keeps_provenance():
    source = SourceContext("/wiki/2/17th_Battalion_(Australia)#P4791#0", "dev", "easy", "Test.")
    document, = documents([source])
    assert document.source_url == "https://en.wikipedia.org/wiki/2/17th_Battalion_(Australia)"


def test_closed_context_keeps_only_active_passages_and_accepts_raw_queries():
    chunker = Chunker(word_tokenizer)
    first = SourceContext("/wiki/One#P39#0", "dev", "easy", "Almgren held office in 1965.")
    second = SourceContext("/wiki/Two#P39#0", "dev", "easy", "Another person in 1965.")
    with closed_context(first, chunker) as index:
        hit, = index.search('"Almgren": 1965?')
        assert hit.text == first.text
        assert index.search("Another") == []
    with closed_context(second, chunker) as index:
        assert index.search("Almgren") == []
        assert index.search("1965")[0].text == second.text
