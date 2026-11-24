"""Fetch, validate, and project official TimeQA JSON Lines."""

import gzip
import json
import os
import shutil
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha1, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

REVISION = "38b05989070c1168b2bef3d5a2656afeeba763dc"
BASE_URL = f"https://raw.githubusercontent.com/wenhuchen/Time-Sensitive-QA/{REVISION}/dataset"
SPLITS = ("train", "dev", "test")


@dataclass(frozen=True)
class Source:
    filename: str
    split: str
    level: str
    size: int
    blob_sha1: str


SOURCES = (
    Source("train.easy.json.gzip", "train", "easy", 30_885_439, "165a96c887f8845bd9f440ebf0883afce5be99fa"),
    Source("train.hard.json.gzip", "train", "hard", 31_138_202, "3981af3f1e524e383ed5d8955b2d5f5f1ed7fc21"),
    Source("dev.easy.json", "dev", "easy", 64_416_837, "0ddb49d563dc5741dc37846f2ec41661b9e09102"),
    Source("dev.hard.json", "dev", "hard", 65_821_332, "dc5ebfc88bd986ec5d07138d85f553249e0540c0"),
    Source("test.easy.json", "test", "easy", 64_757_400, "a54c48bc6afa19149b8fe9c2eb59d25b103db5e0"),
    Source("test.hard.json", "test", "hard", 66_541_626, "17032b712bc759388f569596c9efc1daf432fd77"),
)


@dataclass(frozen=True)
class QARow:
    split: str
    level: str
    idx: str
    question: str
    context: str
    targets: tuple[str, ...]

    @property
    def key(self) -> tuple[str, str, str]:
        return self.split, self.level, self.idx


@dataclass(frozen=True)
class SourceContext:
    source_idx: str
    split: str
    level: str
    text: str


def project_context(row: QARow) -> SourceContext:
    return SourceContext(row.idx, row.split, row.level, row.context)


def source_digest(path: Path, source: Source) -> str:
    """Check pinned Git blob identity and return a SHA-256 file digest."""
    blob = sha1(f"blob {source.size}\0".encode(), usedforsecurity=False)
    digest = sha256()
    size = 0
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            size += len(block)
            blob.update(block)
            digest.update(block)
    if size != source.size or blob.hexdigest() != source.blob_sha1:
        raise ValueError(f"{source.filename}: Git blob checksum or length mismatch")
    return digest.hexdigest()


def _fetch_source(raw_dir: Path, source: Source) -> None:
    destination = raw_dir / source.filename
    if destination.is_file():
        try:
            source_digest(destination, source)
        except ValueError:
            pass
        else:
            return
    with NamedTemporaryFile(dir=raw_dir, suffix=".part", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        url = f"{BASE_URL}/{source.filename}?raw=1"
        with urlopen(url, timeout=60) as response, temporary.open("wb") as handle:
            shutil.copyfileobj(response, handle, length=1024 * 1024)
        source_digest(temporary, source)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def fetch_dataset(raw_dir: Path, sources: tuple[Source, ...] = SOURCES) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda source: _fetch_source(raw_dir, source), sources))


def iter_rows(raw_dir: Path, source: Source) -> Iterator[QARow]:
    path = raw_dir / source.filename
    read = gzip.open if path.suffix == ".gzip" else open
    with read(path, "rb") as handle:
        for number, line in enumerate(handle, start=1):
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError("expected an object")
                for name in ("idx", "question", "context"):
                    if not isinstance(obj.get(name), str) or not obj[name].strip():
                        raise ValueError(f"{name} must be a nonempty string")
                    obj[name].encode("utf-8")
                targets = obj.get("targets")
                if not isinstance(targets, list) or any(not isinstance(t, str) for t in targets):
                    raise ValueError("targets must be a list of strings")
            except ValueError as exc:
                raise ValueError(f"{source.filename}:{number}: {exc}") from exc
            yield QARow(
                source.split,
                source.level,
                obj["idx"],
                obj["question"],
                obj["context"],
                tuple(target.strip() for target in targets if target.strip()),
            )


def inspect_dataset(raw_dir: Path, sources: tuple[Source, ...] = SOURCES) -> dict:
    unique_contexts: set[str] = set()
    totals = dict(rows=0, empty_targets=0, duplicate_contexts=0)
    files = []
    for source in sources:
        digest = source_digest(raw_dir / source.filename, source)
        lengths = []
        empty = 0
        repeated = 0
        keys = set()
        for row in iter_rows(raw_dir, source):
            if row.key in keys:
                raise ValueError(f"{source.filename}:{len(lengths) + 1}: duplicate QA identity")
            keys.add(row.key)
            lengths.append(len(row.context))
            empty += not row.targets
            context_hash = sha256(row.context.encode()).hexdigest()
            repeated += context_hash in unique_contexts
            unique_contexts.add(context_hash)
        counts = dict(rows=len(lengths), empty_targets=empty, duplicate_contexts=repeated)
        for key, count in counts.items():
            totals[key] += count
        files.append({
            "filename": source.filename,
            "split": source.split,
            "level": source.level,
            "sha256": digest,
            "git_blob_sha1": source.blob_sha1,
            **counts,
            "context_characters": {
                "min": min(lengths, default=0),
                "max": max(lengths, default=0),
                "mean": round(sum(lengths) / len(lengths), 2) if lengths else 0,
            },
        })
    return {"dataset_revision": REVISION, "files": files, "totals": totals}
