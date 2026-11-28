"""Build and open immutable local retrieval generations."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import file_digest, sha256
from importlib.metadata import version
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import faiss
import numpy as np

from chronos.embeddings import (
    COMPUTE_DTYPES, DIMENSION, MODEL, MODEL_REVISION, PASSAGE_PREFIX, QUERY_PREFIX, E5Encoder,
)
from chronos.passages import (
    CHUNK_TOKENS, CHUNK_VERSION, FTS_TOKENIZER, OVERLAP_TOKENS,
    Chunker, Passage, documents, initialize_store, insert_passages, lexical_ordinals,
)
from chronos.timeqa import REVISION, Source, iter_rows, project_context, source_digest

SCHEMA_VERSION = 1
SQLITE_FILE = "passages.sqlite"
FAISS_FILE = "faiss.index"
ROW_MAP_FILE = "row_to_passage_id.json"
ASSETS = (SQLITE_FILE, FAISS_FILE, ROW_MAP_FILE)
EMBEDDING_CONTRACT = {
    "model": MODEL, "revision": MODEL_REVISION, "dimension": DIMENSION,
    "passage_prefix": PASSAGE_PREFIX, "query_prefix": QUERY_PREFIX,
    "metric": "IndexFlatIP", "normalize": True,
}


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _generation(config: dict) -> str:
    return sha256(_canonical(config)).hexdigest()


@dataclass
class RetrievalIndex:
    connection: sqlite3.Connection
    dense: faiss.Index
    row_to_passage_id: tuple[str, ...]
    manifest: dict

    def lexical_search(self, query: str, limit: int = 30) -> list[str]:
        return [self.row_to_passage_id[i] for i in lexical_ordinals(self.connection, query, limit)]

    def lookup(self, passage_id: str) -> Passage | None:
        row = self.connection.execute(
            """SELECT passage_id, document_id, context_hash, chunk_index, text, content_hash,
                      source_idx, source_url FROM passages WHERE passage_id = ?""",
            (passage_id,),
        ).fetchone()
        return Passage(*row) if row else None

    def neighbors(self, passage: Passage) -> list[Passage]:
        rows = self.connection.execute(
            """SELECT passage_id, document_id, context_hash, chunk_index, text, content_hash,
                      source_idx, source_url FROM passages
               WHERE document_id = ? AND context_hash = ? AND chunk_index IN (?, ?)""",
            (passage.document_id, passage.context_hash, passage.chunk_index - 1, passage.chunk_index + 1),
        )
        return [Passage(*row) for row in rows]


@dataclass(frozen=True)
class LoadedIndex:
    uri: str
    dense: faiss.Index
    row_to_passage_id: tuple[str, ...]
    manifest: dict

    @contextmanager
    def connect(self) -> Iterator[RetrievalIndex]:
        with closing(sqlite3.connect(self.uri, uri=True)) as connection:
            yield RetrievalIndex(connection, self.dense, self.row_to_passage_id, self.manifest)


def load_index(directory: Path, *, expected_generation: str | None = None) -> LoadedIndex:
    """Open a trusted local generation after validating its manifest and mapping."""
    manifest = json.loads((directory / "manifest.json").read_bytes())
    config = manifest["config"]
    generation = manifest["corpus_version"]
    if config["schema_version"] != SCHEMA_VERSION or _generation(config) != generation:
        raise ValueError("index manifest version or configuration checksum mismatch")
    if expected_generation is not None and generation != expected_generation:
        raise ValueError("index manifest does not match requested generation")
    if any(config["embedding"].get(key) != value for key, value in EMBEDDING_CONTRACT.items()):
        raise ValueError("index embedding contract does not match the query encoder")
    if set(manifest["files"]) != set(ASSETS):
        raise ValueError("invalid index asset list")
    for filename in ASSETS:
        if _sha(directory / filename) != manifest["files"][filename]:
            raise ValueError(f"{filename}: artifact checksum mismatch")

    ids = tuple(json.loads((directory / ROW_MAP_FILE).read_bytes()))
    uri = (directory / SQLITE_FILE).resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        rows = connection.execute("SELECT ordinal, passage_id, corpus_version FROM passages ORDER BY ordinal")
        counts = manifest["counts"]
        if not ids or len(ids) != counts["passages"] or any(
            row != (ordinal, passage_id, generation)
            for ordinal, (passage_id, row) in enumerate(zip(ids, rows, strict=False))
        ) or connection.execute("SELECT count(*) FROM passages").fetchone()[0] != len(ids):
            raise ValueError("passage ordinal mapping does not match SQLite")
        if connection.execute("SELECT count(*) FROM document_origins").fetchone()[0] != counts["origins"]:
            raise ValueError("document origin count mismatch")
        dense = faiss.read_index(str(directory / FAISS_FILE))
        if (
            not isinstance(dense, faiss.IndexFlat)
            or dense.metric_type != faiss.METRIC_INNER_PRODUCT
            or dense.d != DIMENSION
            or dense.ntotal != len(ids)
        ):
            raise ValueError("FAISS dimension, metric, or row count mismatch")
    return LoadedIndex(uri, dense, ids, manifest)


@contextmanager
def open_index(directory: Path, *, expected_generation: str | None = None) -> Iterator[RetrievalIndex]:
    with load_index(directory, expected_generation=expected_generation).connect() as index:
        yield index


def verify_index(directory: Path, *, expected_generation: str | None = None) -> dict:
    with open_index(directory, expected_generation=expected_generation) as index:
        if index.connection.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("SQLite integrity check failed")
        documents_count = index.connection.execute(
            "SELECT count(*) FROM (SELECT DISTINCT document_id, context_hash FROM passages)"
        ).fetchone()[0]
        if documents_count != index.manifest["counts"]["documents"]:
            raise ValueError("SQLite document count mismatch")
        return index.manifest


def _write_store(directory, passages, corpus, generation):
    with closing(sqlite3.connect(directory / SQLITE_FILE)) as connection:
        with connection:
            initialize_store(connection)
            connection.execute("""
                CREATE TABLE document_origins (
                    document_id TEXT NOT NULL, context_hash TEXT NOT NULL, split TEXT NOT NULL,
                    level TEXT NOT NULL, source_idx TEXT NOT NULL,
                    PRIMARY KEY(document_id, context_hash, split, level, source_idx)
                ) WITHOUT ROWID
            """)
            connection.executemany(
                "INSERT INTO document_origins VALUES (?, ?, ?, ?, ?)",
                ((doc.document_id, doc.context_hash, *origin) for doc in corpus for origin in doc.origins),
            )
            insert_passages(connection, passages, generation)
            connection.execute("INSERT INTO passages_fts(passages_fts, rank) VALUES ('integrity-check', 1)")


def build_index(
    raw_dir: Path,
    artifact_dir: Path,
    sources: tuple[Source, ...],
    *,
    limit_per_file: int | None = None,
    cases: set[tuple[str, str, str]] | None = None,
    batch_size: int = 8,
    device: str = "cpu",
    progress=None,
) -> Path:
    if not sources or batch_size < 1 or (limit_per_file is not None and limit_per_file < 1):
        raise ValueError("build requires sources and positive limits")
    if cases is not None and (not cases or limit_per_file is not None):
        raise ValueError("a case selection must be nonempty and cannot be combined with a file limit")
    if device not in COMPUTE_DTYPES:
        raise ValueError("device must be cpu or cuda")
    files = [
        {"filename": source.filename, "split": source.split, "level": source.level,
         "sha256": source_digest(raw_dir / source.filename, source)}
        for source in sources
    ]
    config = {
        "schema_version": SCHEMA_VERSION,
        "mode": "corpus_rag",
        "dataset_revision": REVISION,
        "sources": files,
        "limit_per_file": limit_per_file,
        "chunking": {"version": CHUNK_VERSION, "tokens": CHUNK_TOKENS, "overlap": OVERLAP_TOKENS},
        "bm25_tokenizer": FTS_TOKENIZER,
        "embedding": EMBEDDING_CONTRACT | {
            "batch_size": batch_size, "device": device, "compute_dtype": COMPUTE_DTYPES[device],
        },
        "dependencies": {name: version(name) for name in (
            "torch", "transformers", "tokenizers", "sentence-transformers", "faiss-cpu", "numpy"
        )} | {"sqlite": sqlite3.sqlite_version},
    }
    if cases is not None:
        config["cases"] = sorted(cases)
    generation = _generation(config)
    final = artifact_dir / generation
    if final.exists():
        verify_index(final, expected_generation=generation)
        return final

    start = monotonic()
    rows = (
        row for source in sources
        for row in islice(iter_rows(raw_dir, source), limit_per_file)
    )
    if cases is not None:
        selected = {row.key: row for row in rows if row.key in cases}
        if missing := cases.difference(selected):
            raise ValueError(f"TimeQA cases not found: {sorted(missing)}")
        rows = iter(selected.values())
    corpus = documents(project_context(row) for row in rows)
    if not corpus:
        raise ValueError("no source contexts to index")
    encoder = E5Encoder(batch_size, device)
    chunker = Chunker(encoder.tokenizer)
    passages = sorted(
        (passage for document in corpus for passage in chunker.split(document)),
        key=lambda passage: passage.passage_id,
    )
    total = len(passages)
    if progress:
        progress(f"Prepared {len(corpus):,} documents and {total:,} passages")

    artifact_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".building-", dir=artifact_dir) as path:
        directory = Path(path)
        _write_store(directory, passages, corpus, generation)
        dense = faiss.IndexFlatIP(DIMENSION)
        last_update = monotonic()
        for offset in range(0, total, batch_size):
            texts = [p.text for p in passages[offset:offset + batch_size]]
            vectors = np.ascontiguousarray(encoder.encode_passages(texts), dtype=np.float32)
            if vectors.shape != (len(texts), DIMENSION) or not np.allclose(
                np.linalg.norm(vectors, axis=1), 1, atol=1e-4, rtol=0,
            ):
                raise ValueError(f"invalid normalized embeddings at row {offset}")
            dense.add(vectors)
            if progress and (monotonic() - last_update >= 30 or dense.ntotal == total):
                progress(f"Embedded {dense.ntotal:,}/{total:,} passages")
                last_update = monotonic()
        faiss.write_index(dense, str(directory / FAISS_FILE))
        (directory / ROW_MAP_FILE).write_bytes(_canonical([p.passage_id for p in passages]))
        counts = dict(documents=len(corpus), passages=total, origins=sum(len(d.origins) for d in corpus))
        manifest = {
            "corpus_version": generation,
            "config": config,
            "counts": counts,
            "files": {name: _sha(directory / name) for name in ASSETS},
            "duration_seconds": round(monotonic() - start, 2),
            "artifact_bytes": sum((directory / name).stat().st_size for name in ASSETS),
        }
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        verify_index(directory, expected_generation=generation)
        try:
            directory.rename(final)
        except OSError:
            if not final.is_dir():
                raise
            verify_index(final, expected_generation=generation)
    return final
