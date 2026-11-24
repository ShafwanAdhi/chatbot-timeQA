import gzip
import json
from dataclasses import asdict
from hashlib import sha1

import pytest

from chronos.timeqa import Source, inspect_dataset, iter_rows, project_context


def write_source(path, content, split="dev", level="easy"):
    raw = gzip.compress(content) if path.suffix == ".gzip" else content
    path.write_bytes(raw)
    digest = sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    return Source(path.name, split, level, len(raw), digest)


def test_streams_both_formats_and_namespaces_qa_identity(tmp_path):
    content = (
        b'{"idx":"/wiki/Example#P39#0","context":"Original text.",'
        b'"question":"QUESTION_MARKER","targets":["  "],"from":["ANNOTATION_MARKER"]}\n'
    )
    easy = write_source(tmp_path / "dev.easy.json", content)
    hard = write_source(tmp_path / "train.hard.json.gzip", content, "train", "hard")
    first = next(iter_rows(tmp_path, easy))
    second = next(iter_rows(tmp_path, hard))
    assert first.key == ("dev", "easy", "/wiki/Example#P39#0")
    assert second.key == ("train", "hard", "/wiki/Example#P39#0")
    assert first.targets == ()
    assert asdict(project_context(first)) == {
        "source_idx": "/wiki/Example#P39#0",
        "split": "dev",
        "level": "easy",
        "text": "Original text.",
    }
    report = inspect_dataset(tmp_path, (easy, hard))
    assert report["totals"] == {"rows": 2, "empty_targets": 2, "duplicate_contexts": 1}
    assert "QUESTION_MARKER" not in json.dumps(report)
    assert "ANNOTATION_MARKER" not in json.dumps(report)


def test_invalid_json_reports_file_and_line(tmp_path):
    data = b'{"idx":"0","context":"text","question":"Q","targets":["a"]}\n{\n'
    source = write_source(tmp_path / "dev.easy.json", data)
    with pytest.raises(ValueError, match=r"dev\.easy\.json:2:"):
        list(iter_rows(tmp_path, source))


def test_checksum_failure_stops_audit(tmp_path):
    path = tmp_path / "dev.easy.json"
    source = write_source(path, b"test")
    path.write_bytes(b"fake")
    with pytest.raises(ValueError, match="Git blob checksum"):
        inspect_dataset(tmp_path, (source,))
