import json
from hashlib import sha256

from chronos.artifacts import build_index, open_index, verify_index

import numpy as np
import pytest
from test_passages import word_tokenizer
from test_timeqa import write_source


class FixtureEncoder:
    tokenizer = staticmethod(word_tokenizer)

    def encode_passages(self, texts):
        assert all("SECRET_" not in text for text in texts)
        vectors = np.zeros((len(texts), 768), dtype=np.float32)
        for row, text in zip(vectors, texts, strict=True):
            row[int("Almgren" not in text)] = 1
        return vectors


def corpus(tmp_path):
    data = b"".join(
        json.dumps({
            "idx": f"/wiki/Example_{index}#P39#0",
            "context": context,
            "question": "SECRET_QUESTION",
            "targets": ["SECRET_TARGET"],
            "paragraphs": ["SECRET_ANNOTATION"],
        }).encode() + b"\n"
        for index, context in enumerate(["Almgren held office in 1965.", "Chief of the Army."])
    )
    return (write_source(tmp_path / "dev.easy.json", data),)


def test_reloads_both_indexes_with_exact_ids_and_no_labels(tmp_path):
    sources = corpus(tmp_path)
    root = tmp_path / "artifacts"
    folder = build_index(tmp_path, root, sources, encoder_factory=FixtureEncoder)
    report = verify_index(folder)
    assert report["counts"] == {"documents": 2, "passages": 2, "origins": 2}
    query = np.eye(1, 768, dtype=np.float32)
    with open_index(folder) as index:
        lexical, = index.lexical_search("Almgren")
        _, ordinals = index.dense.search(query, 1)
        assert index.row_to_passage_id[ordinals[0, 0]] == lexical
        assert index.lookup(lexical).text == "Almgren held office in 1965."
        assert index.lexical_search("SECRET_QUESTION SECRET_TARGET SECRET_ANNOTATION") == []
    for path in folder.iterdir():
        assert b"SECRET_" not in path.read_bytes()

    def unexpected_encoder():
        pytest.fail("reuse should not load the encoder")

    assert build_index(tmp_path, root, sources, encoder_factory=unexpected_encoder) == folder


def test_mismatched_mapping_fails_even_with_a_matching_file_checksum(tmp_path):
    folder = build_index(tmp_path, tmp_path / "artifacts", corpus(tmp_path), encoder_factory=FixtureEncoder)
    rows = folder / "row_to_passage_id.json"
    data = json.dumps(list(reversed(json.loads(rows.read_text())))).encode()
    rows.write_bytes(data)
    manifest = folder / "manifest.json"
    report = json.loads(manifest.read_text())
    report["files"][rows.name] = sha256(data).hexdigest()
    manifest.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="ordinal mapping"):
        verify_index(folder)


def test_interrupted_build_preserves_previous_generation(tmp_path):
    sources = corpus(tmp_path)
    root = tmp_path / "artifacts"
    previous = build_index(tmp_path, root, sources, limit_per_file=1, encoder_factory=FixtureEncoder)

    class InterruptedEncoder(FixtureEncoder):
        def encode_passages(self, texts):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        build_index(tmp_path, root, sources, encoder_factory=InterruptedEncoder)
    assert list(root.iterdir()) == [previous]
    assert verify_index(previous)["counts"]["passages"] == 1
