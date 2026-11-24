"""Exact source chunking and shared lexical retrieval."""

import json
import re
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
from urllib.parse import quote, unquote

from chronos.timeqa import SourceContext

CHUNK_TOKENS = 256
OVERLAP_TOKENS = 48
CHUNK_VERSION = 2
FTS_TOKENIZER = "unicode61 remove_diacritics 0"
BOUNDARY = re.compile(r"\n\s*\n|(?<=[.!?])\s+")
WORDS = re.compile(r"[^\W_]+")


def _text_hash(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Document:
    document_id: str
    context_hash: str
    text: str
    source_url: str | None
    origins: tuple[tuple[str, str, str], ...]


@dataclass(frozen=True)
class Passage:
    passage_id: str
    document_id: str
    context_hash: str
    chunk_index: int
    text: str
    content_hash: str
    source_idx: str
    source_url: str | None


def _page_identity(source: SourceContext) -> tuple[str, str | None]:
    path = source.source_idx.partition("#")[0]
    if path.startswith("/wiki/"):
        title = unquote(path[len("/wiki/"):]).strip().replace(" ", "_")
        if all(part and part not in (".", "..") for part in title.split("/")):
            slug = quote(title, safe="()_/")
            return f"wiki:{slug}", f"https://en.wikipedia.org/wiki/{slug}"
    return f"context:{_text_hash(' '.join(source.text.split()))}", None


def documents(contexts: Iterable[SourceContext]) -> list[Document]:
    texts: dict[tuple[str, str], tuple[str, str | None]] = {}
    origins: dict[tuple[str, str], set[tuple[str, str, str]]] = {}
    for source in contexts:
        document_id, url = _page_identity(source)
        key = document_id, _text_hash(source.text)
        texts.setdefault(key, (source.text, url))
        origins.setdefault(key, set()).add((source.split, source.level, source.source_idx))
    return [
        Document(*key, *texts[key], tuple(sorted(origins[key])))
        for key in sorted(texts)
    ]


class Chunker:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def split(self, document: Document) -> tuple[Passage, ...]:
        result = []
        for index, text in enumerate(self._chunks(document.text)):
            text_hash = _text_hash(text)
            identity = json.dumps([document.document_id, document.context_hash, index, text_hash])
            result.append(Passage(
                _text_hash(identity), document.document_id, document.context_hash,
                index, text, text_hash, document.origins[0][2], document.source_url,
            ))
        return tuple(result)

    def _chunks(self, text: str) -> Iterator[str]:
        tokens = self.tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
        )["offset_mapping"]
        starts = [start for start, _ in tokens]
        if len(starts) <= CHUNK_TOKENS:
            yield text
            return
        boundaries = {match.end() for match in BOUNDARY.finditer(text)}
        start = 0
        while start < len(starts):
            end = min(start + CHUNK_TOKENS, len(starts))
            if end < len(starts):
                for cut in range(end, end - OVERLAP_TOKENS, -1):
                    if starts[cut] in boundaries:
                        end = cut
                        break
            char_start = starts[start] if start else 0
            while end > start:
                char_end = starts[end] if end < len(starts) else len(text)
                chunk = text[char_start:char_end]
                if chunk and len(self.tokenizer(
                    chunk, add_special_tokens=False, verbose=False
                )["input_ids"]) <= CHUNK_TOKENS:
                    break
                end -= 1
            else:
                raise ValueError("tokenizer could not split source text")
            yield chunk
            if end == len(starts):
                return
            start = max(start + 1, end - OVERLAP_TOKENS)


def initialize_store(connection: sqlite3.Connection) -> None:
    connection.executescript(f"""
        CREATE TABLE passages (
            ordinal INTEGER PRIMARY KEY,
            passage_id TEXT UNIQUE NOT NULL,
            document_id TEXT NOT NULL,
            context_hash TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            text TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            source_idx TEXT NOT NULL,
            source_url TEXT,
            corpus_version TEXT NOT NULL
        );
        CREATE INDEX passages_document ON passages(document_id, context_hash);
        CREATE VIRTUAL TABLE passages_fts USING fts5(
            text, content='passages', content_rowid='ordinal', tokenize='{FTS_TOKENIZER}'
        );
    """)


def insert_passages(connection: sqlite3.Connection, passages: Iterable[Passage], version: str) -> None:
    connection.executemany(
        "INSERT INTO passages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            (i, p.passage_id, p.document_id, p.context_hash, p.chunk_index,
             p.text, p.content_hash, p.source_idx, p.source_url, version)
            for i, p in enumerate(passages)
        ),
    )
    connection.execute("INSERT INTO passages_fts(rowid, text) SELECT ordinal, text FROM passages")


def lexical_ordinals(connection: sqlite3.Connection, query: str, limit: int = 30) -> list[int]:
    terms = dict.fromkeys(WORDS.findall(query))
    if not terms or limit <= 0:
        return []
    expression = " OR ".join(f'"{term}"' for term in terms)
    return [
        ordinal for (ordinal,) in connection.execute(
            """SELECT p.ordinal FROM passages_fts
               JOIN passages AS p ON p.ordinal = passages_fts.rowid
               WHERE passages_fts MATCH ?
               ORDER BY bm25(passages_fts), p.passage_id LIMIT ?""",
            (expression, limit),
        )
    ]


@dataclass
class ClosedContext:
    connection: sqlite3.Connection
    passages: tuple[Passage, ...]

    def search(self, query: str, limit: int = 30) -> list[Passage]:
        return [self.passages[i] for i in lexical_ordinals(self.connection, query, limit)]


@contextmanager
def closed_context(source: SourceContext, chunker: Chunker) -> Iterator[ClosedContext]:
    document, = documents([source])
    passages = chunker.split(document)
    with closing(sqlite3.connect(":memory:")) as connection:
        initialize_store(connection)
        insert_passages(connection, passages, "closed_context")
        yield ClosedContext(connection, passages)
