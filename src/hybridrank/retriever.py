from typing import Dict, List, Tuple
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from .chunker import Chunk


class HybridRetriever:
    def __init__(self, chunks: List[Chunk], model_name: str = "all-MiniLM-L6-v2") -> None:
        self.chunks = chunks
        self.tokenized_corpus = [self._tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

        self.model = SentenceTransformer(model_name)
        self.embeddings = self.model.encode(
            [c.text for c in chunks],
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return "".join(ch.lower() if ch.isalnum() else " " for ch in text).split()

    def search_bm25(self, query: str, top_k: int = 5) -> List[Tuple[Chunk, float]]:
        scores = self.bm25.get_scores(self._tokenize(query))
        ranked = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[i], float(scores[i])) for i in ranked]

    def search_dense(self, query: str, top_k: int = 5) -> List[Tuple[Chunk, float]]:
        q_emb = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        scores = np.dot(self.embeddings, q_emb)
        ranked = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[i], float(scores[i])) for i in ranked]

    def search_hybrid(
        self, query: str, top_k: int = 5, rrf_k: int = 60, candidate_k: int = 20
    ) -> List[Tuple[Chunk, float]]:
        """Fuse BM25 and Dense rankings using Reciprocal Rank Fusion (RRF)."""
        pool = min(len(self.chunks), max(top_k, candidate_k))
        bm25_hits = self.search_bm25(query, top_k=pool)
        dense_hits = self.search_dense(query, top_k=pool)

        rrf_scores: Dict[str, float] = {}
        chunk_map: Dict[str, Chunk] = {}

        for rank, (chunk, _) in enumerate(bm25_hits, start=1):
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            chunk_map[chunk.chunk_id] = chunk

        for rank, (chunk, _) in enumerate(dense_hits, start=1):
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            chunk_map[chunk.chunk_id] = chunk

        sorted_ids = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        return [(chunk_map[cid], score) for cid, score in sorted_ids]
