import json
from hashlib import sha256
from shutil import copytree

import numpy as np
import pytest

from chronos.artifacts import build_index, open_index, verify_index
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


@pytest.fixture(autouse=True)
def fixture_encoder(monkeypatch):
    monkeypatch.setattr("chronos.artifacts.E5Encoder", lambda batch_size, device="cpu": FixtureEncoder())


def corpus(tmp_path, texts=("Almgren held office in 1965.", "Chief of the Army.")):
    data = b"".join(
        json.dumps({
            "idx": f"/wiki/Example_{index}#P39#0",
            "context": context,
            "question": "SECRET_QUESTION",
            "targets": ["SECRET_TARGET"],
            "paragraphs": ["SECRET_ANNOTATION"],
        }).encode() + b"\n"
        for index, context in enumerate(texts)
    )
    return (write_source(tmp_path / "dev.easy.json", data),)


def test_reloads_both_indexes_with_exact_ids_and_no_labels(tmp_path, monkeypatch):
    sources = corpus(tmp_path)
    root = tmp_path / "artifacts"
    folder = build_index(tmp_path, root, sources)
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

    def unexpected_encoder(batch_size, device):
        pytest.fail("reuse should not load the encoder")

    monkeypatch.setattr("chronos.artifacts.E5Encoder", unexpected_encoder)
    assert build_index(tmp_path, root, sources) == folder


def test_mismatched_mapping_fails_even_with_a_matching_file_checksum(tmp_path):
    folder = build_index(tmp_path, tmp_path / "artifacts", corpus(tmp_path))
    rows = folder / "row_to_passage_id.json"
    data = json.dumps(list(reversed(json.loads(rows.read_text())))).encode()
    rows.write_bytes(data)
    manifest = folder / "manifest.json"
    report = json.loads(manifest.read_text())
    report["files"][rows.name] = sha256(data).hexdigest()
    manifest.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="ordinal mapping"):
        verify_index(folder)


def test_interrupted_build_preserves_previous_generation(tmp_path, monkeypatch):
    sources = corpus(tmp_path)
    root = tmp_path / "artifacts"
    previous = build_index(tmp_path, root, sources, limit_per_file=1)

    class InterruptedEncoder(FixtureEncoder):
        def encode_passages(self, texts):
            raise KeyboardInterrupt

    monkeypatch.setattr("chronos.artifacts.E5Encoder", lambda batch_size, device: InterruptedEncoder())
    with pytest.raises(KeyboardInterrupt):
        build_index(tmp_path, root, sources)
    assert list(root.iterdir()) == [previous]
    assert verify_index(previous)["counts"]["passages"] == 1


def test_build_rejects_smoke_generation_at_full_generation_path(tmp_path):
    sources = corpus(tmp_path)
    root = tmp_path / "artifacts"
    smoke = build_index(tmp_path, root, sources, limit_per_file=1)
    full = build_index(tmp_path, root, sources)
    alternate = tmp_path / "alternate"
    copytree(smoke, alternate / full.name)
    with pytest.raises(ValueError, match="requested generation"):
        build_index(tmp_path, alternate, sources)


def test_build_selects_official_cases_without_indexing_other_rows(tmp_path):
    root = tmp_path / "artifacts"
    sources = corpus(tmp_path)
    case = ("dev", "easy", "/wiki/Example_1#P39#0")
    selected = build_index(tmp_path, root, sources, cases={case})
    assert selected != build_index(tmp_path, root, sources, limit_per_file=1)
    with open_index(selected) as index:
        assert index.manifest["config"]["cases"] == [list(case)]
        assert index.lexical_search("Almgren") == []
        result, = index.lexical_search("Chief")
        assert index.lookup(result).source_idx == case[2]

    with pytest.raises(ValueError, match="TimeQA cases not found"):
        build_index(tmp_path, root, sources, cases={("dev", "easy", "missing")})


def test_loader_rejects_a_different_embedding_checkpoint(tmp_path):
    folder = build_index(tmp_path, tmp_path / "artifacts", corpus(tmp_path))
    path = folder / "manifest.json"
    report = json.loads(path.read_text())
    report["config"]["embedding"]["revision"] = "another-checkpoint"
    canonical = json.dumps(report["config"], sort_keys=True, separators=(",", ":")).encode()
    report["corpus_version"] = sha256(canonical).hexdigest()
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="embedding contract"):
        verify_index(folder)


def test_accelerated_build_has_separate_generation_and_precision(tmp_path):
    root = tmp_path / "artifacts"
    sources = corpus(tmp_path)
    cpu = build_index(tmp_path, root, sources)
    gpu = build_index(tmp_path, root, sources, device="cuda")
    assert gpu != cpu
    embedding = verify_index(gpu)["config"]["embedding"]
    assert embedding["device"] == "cuda"
    assert embedding["compute_dtype"] == "float16"
