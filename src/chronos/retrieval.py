"""Hybrid retrieval over a pinned corpus or one supplied context."""

from dataclasses import dataclass
from threading import Lock

import numpy as np

from chronos.artifacts import LoadedIndex
from chronos.passages import Chunker, Passage, closed_context
from chronos.timeqa import SourceContext

CANDIDATES = 30


@dataclass(frozen=True)
class Rank:
    passage_id: str
    bm25_rank: int | None
    dense_rank: int | None
    rrf_score: float


@dataclass(frozen=True)
class Hit:
    passage: Passage
    rank: Rank


def reciprocal_rank_fusion(bm25: list[str], dense: list[str]) -> list[Rank]:
    lexical_ranks = {pid: i for i, pid in enumerate(dict.fromkeys(bm25), 1)}
    dense_ranks = {pid: i for i, pid in enumerate(dict.fromkeys(dense), 1)}
    hits = []
    for pid in lexical_ranks.keys() | dense_ranks.keys():
        left, right = lexical_ranks.get(pid), dense_ranks.get(pid)
        score = sum(1 / (60 + rank) for rank in (left, right) if rank is not None)
        hits.append(Rank(pid, left, right, score))
    return sorted(hits, key=lambda hit: (
        -hit.rrf_score, min(r for r in (hit.bm25_rank, hit.dense_rank) if r is not None),
        hit.passage_id,
    ))


def adjacent_passages(ranked: list[Passage], pool: list[Passage], limit: int) -> list[Passage]:
    positions = {(p.document_id, p.context_hash, p.chunk_index): p for p in pool}
    seen = {p.passage_id for p in ranked}
    result = []
    for passage in ranked:
        for offset in (-1, 1):
            neighbor = positions.get((passage.document_id, passage.context_hash, passage.chunk_index + offset))
            if neighbor is not None and neighbor.passage_id not in seen:
                if len(result) >= limit:
                    return result
                seen.add(neighbor.passage_id)
                result.append(neighbor)
    return result


def _dense_candidates(index, ids, query) -> list[str]:
    scores, rows = index.search(query, min(CANDIDATES + 1, len(ids)))
    if len(ids) > CANDIDATES and scores[0, CANDIDATES - 1] == scores[0, CANDIDATES]:
        # Resolve a tie at the FAISS cutoff using the same ID order as other ties.
        scores, rows = index.search(query, len(ids))
    ranked = sorted((-float(score), ids[row]) for score, row in zip(scores[0], rows[0]) if row >= 0)
    return [pid for _, pid in ranked[:CANDIDATES]]


class HybridRetriever:
    def __init__(self, encoder, corpus: LoadedIndex | None = None):
        self.encoder = encoder
        self.corpus = corpus
        self.encoder_lock = Lock()

    def retrieve(self, question: str, top_k: int = 5, *, source: SourceContext | None = None) -> list[Hit]:
        if not 1 <= top_k <= CANDIDATES:
            raise ValueError("top_k must be between 1 and 30")
        with self.encoder_lock:
            query = np.ascontiguousarray(self.encoder.encode_queries([question]), dtype=np.float32)
        if source is not None:
            return self._retrieve_context(question, top_k, source, query)
        if self.corpus is None:
            raise ValueError("corpus index unavailable")
        with self.corpus.connect() as index:
            lexical = index.lexical_search(question, CANDIDATES)
            dense = _dense_candidates(index.dense, index.row_to_passage_id, query)
            hits = []
            for rank in reciprocal_rank_fusion(lexical, dense)[:top_k]:
                passage = index.lookup(rank.passage_id)
                if passage is None:
                    raise ValueError("ranked passage missing from corpus")
                hits.append(Hit(passage, rank))
            return hits

    def _retrieve_context(self, question, top_k, source, query) -> list[Hit]:
        with closed_context(source, Chunker(self.encoder.tokenizer)) as context:
            passages = {p.passage_id: p for p in context.passages}
            lexical = [p.passage_id for p in context.search(question, CANDIDATES)]
            with self.encoder_lock:
                vectors = self.encoder.encode_passages([p.text for p in passages.values()])
            dense = sorted(zip(-(vectors @ query[0]), passages))[:CANDIDATES]
            ranks = reciprocal_rank_fusion(lexical, [pid for _, pid in dense])
            return [Hit(passages[rank.passage_id], rank) for rank in ranks[:top_k]]

    def expand_context(self, hits: list[Hit], source: SourceContext) -> list[Hit]:
        with closed_context(source, Chunker(self.encoder.tokenizer)) as context:
            neighbors = adjacent_passages([hit.passage for hit in hits], list(context.passages), 3)
        return hits + [Hit(p, Rank(p.passage_id, None, None, 0.0)) for p in neighbors]

    def expand_history(self, hits: list[Hit], query: str | None, *,
                       source: SourceContext | None) -> list[Hit]:
        if query is not None:
            seen = {hit.passage.passage_id for hit in hits}
            broader = self.retrieve(query, min(len(seen) + 3, CANDIDATES), source=source)
            return hits + [hit for hit in broader if hit.passage.passage_id not in seen][:3]
        if source is not None:
            return self.expand_context(hits, source)
        if self.corpus is None:
            raise ValueError("corpus index unavailable")
        ranked = [hit.passage for hit in hits]
        with self.corpus.connect() as index:
            neighbors = adjacent_passages(ranked, [p for hit in ranked for p in index.neighbors(hit)], 3)
        return hits + [Hit(p, Rank(p.passage_id, None, None, 0.0)) for p in neighbors]
