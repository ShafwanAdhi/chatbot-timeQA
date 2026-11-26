import numpy as np

from chronos.retrieval import HybridRetriever, reciprocal_rank_fusion
from chronos.timeqa import SourceContext
from test_passages import word_tokenizer


def test_rrf_uses_one_based_ranks_and_breaks_ties_by_id():
    hits = reciprocal_rank_fusion(["b", "shared"], ["a", "shared"])
    assert [hit.passage_id for hit in hits] == ["shared", "a", "b"]
    assert hits[0].rrf_score == 2 / 62
    assert hits[1].bm25_rank is None
    assert hits[2].dense_rank is None


def test_closed_context_dense_recovers_a_lexical_miss():
    class Encoder:
        tokenizer = staticmethod(word_tokenizer)

        def encode_passages(self, texts):
            assert texts == ["Almgren held office."]
            return np.array([[1., 0.]], dtype=np.float32)

        def encode_queries(self, texts):
            return np.array([[1., 0.]], dtype=np.float32)

    retriever = HybridRetriever(Encoder())
    source = SourceContext("/wiki/Almgren#P39#0", "dev", "easy", "Almgren held office.")
    hit, = retriever.retrieve("Jabatannya?", source=source)
    assert hit.passage.text == source.text
    assert hit.rank.dense_rank == 1
    assert hit.rank.bm25_rank is None
from chronos.passages import Passage


def test_neighbor_expansion_preserves_rank_and_document_version():
    from chronos.retrieval import adjacent_passages

    def passage(idx, version="v1"):
        return Passage(f"{version}-{idx}", "doc", version, idx, str(idx), "", "", None)

    pool = [passage(i) for i in range(7)] + [passage(2, "v2")]
    assert adjacent_passages([pool[3], pool[1]], pool, 3) == [pool[2], pool[4], pool[0]]
