"""
Hybrid retrieval service — combine BM25 sparse search with FAISS dense
vector search using Reciprocal Rank Fusion (RRF).

Architecture:
    Query
      ├─→ FAISS Dense Search  ──→ [(chunk, dense_score), ...]
      ├─→ BM25 Sparse Search  ──→ [(chunk, bm25_score),  ...]
      └─→ Reciprocal Rank Fusion ──→ [(chunk, fused_score), ...]
                                           │
                                           ▼
                                      Top-K Results

Why RRF over linear score fusion?
    - RRF is rank-based, not score-based → no need to normalize disparate scales
    - Robust across different retrieval methods
    - Single tunable parameter (k=60 by default)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from rank_bm25 import BM25Okapi

from app.config import get_settings
from app.models.schemas import Chunk
from app.services.embedding_service import EmbeddingService
from app.utils.logger import logger


# ── Data classes ─────────────────────────────────────────────

@dataclass
class RetrievalResult:
    """A single retrieval result with provenance scores."""

    chunk: Chunk
    dense_score: float = 0.0
    sparse_score: float = 0.0
    fused_score: float = 0.0
    dense_rank: int = 0
    sparse_rank: int = 0


# ── BM25 Index ───────────────────────────────────────────────

class BM25Index:
    """
    Maintain a per-video BM25 index over chunk texts.

    The index is built in-memory alongside the FAISS index during the
    /process pipeline.  For persistence we rely on the chunk texts
    already stored in ``chunks.json`` and rebuild lazily.
    """

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        tokenized = [self._tokenize(c.text) for c in chunks]
        self.index = BM25Okapi(tokenized)
        logger.info("BM25 index built: %d documents", len(chunks))

    # ── Tokeniser ────────────────────────────────────────────

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """
        Simple whitespace + punctuation tokeniser.

        For Turkish / multilingual corpora a more sophisticated tokeniser
        (e.g. SentencePiece) would be better, but BM25Okapi works well
        with lowercased word tokens for keyword matching.
        """
        text = text.lower()
        text = re.sub(r"[^\w\s]", " ", text)
        return text.split()

    # ── Search ───────────────────────────────────────────────

    def search(self, query: str, top_k: int = 10) -> list[tuple[Chunk, float]]:
        """
        Return top-k chunks ranked by BM25 relevance.

        Args:
            query: Raw user query string.
            top_k: Number of results to return.

        Returns:
            List of (Chunk, bm25_score) tuples, highest score first.
        """
        tokenized_query = self._tokenize(query)
        scores = self.index.get_scores(tokenized_query)

        # Pair each chunk with its score and sort descending
        scored = [(self.chunks[i], float(scores[i])) for i in range(len(self.chunks))]
        scored.sort(key=lambda x: x[1], reverse=True)

        return scored[:top_k]


# ── Hybrid Retrieval Service ─────────────────────────────────

class HybridRetrievalService:
    """
    Hybrid retrieval combining dense (FAISS) and sparse (BM25) search
    with Reciprocal Rank Fusion.

    Usage:
        hybrid = HybridRetrievalService(embedding_service)
        hybrid.build_index(video_id, chunks)        # called during /process
        results = hybrid.search(video_id, query)     # called during /ask
    """

    def __init__(
        self,
        embedding_service: EmbeddingService,
        dense_weight: float = 0.6,
        sparse_weight: float = 0.4,
        rrf_k: int = 60,
    ) -> None:
        """
        Args:
            embedding_service: Shared FAISS embedding service instance.
            dense_weight: Weight for dense retrieval in RRF (0-1).
            sparse_weight: Weight for sparse retrieval in RRF (0-1).
            rrf_k: RRF smoothing constant (higher = more uniform).
        """
        self.settings = get_settings()
        self.embedding_service = embedding_service
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.rrf_k = rrf_k

        # Per-video BM25 indexes (in-memory cache)
        self._bm25_indexes: dict[str, BM25Index] = {}

    # ── Index lifecycle ──────────────────────────────────────

    def build_bm25_index(self, video_id: str, chunks: list[Chunk]) -> None:
        """
        Build BM25 index for a video's chunks.

        Called during the /process pipeline, right after FAISS index is built.

        Args:
            video_id: Unique video identifier.
            chunks: Chunked transcript segments.
        """
        self._bm25_indexes[video_id] = BM25Index(chunks)
        logger.info("Hybrid index ready for video %s (BM25 + FAISS)", video_id)

    def _get_bm25_index(self, video_id: str) -> BM25Index:
        """
        Retrieve or lazily rebuild the BM25 index.

        If the index is not in memory (e.g. after server restart), we
        rebuild it from the chunks stored in the EmbeddingService.
        """
        if video_id not in self._bm25_indexes:
            # Rebuild from FAISS chunk store
            _, chunks = self.embedding_service._get_index(video_id)
            self._bm25_indexes[video_id] = BM25Index(chunks)
            logger.info("BM25 index rebuilt lazily for video %s", video_id)
        return self._bm25_indexes[video_id]

    # ── Hybrid search ────────────────────────────────────────

    def search(
        self,
        video_id: str,
        query: str,
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        """
        Perform hybrid retrieval: dense + sparse → RRF fusion.

        Args:
            video_id: Video identifier.
            query: User query string.
            top_k: Number of results to return (default from settings).

        Returns:
            List of RetrievalResult objects sorted by fused_score (descending).
        """
        top_k = top_k or self.settings.rag_top_k
        # Retrieve more candidates than top_k for better fusion
        candidate_k = min(top_k * 3, 50)

        # 1. Dense retrieval (FAISS)
        dense_results = self.embedding_service.search(video_id, query, top_k=candidate_k)

        # 2. Sparse retrieval (BM25)
        bm25_index = self._get_bm25_index(video_id)
        sparse_results = bm25_index.search(query, top_k=candidate_k)

        # 3. Reciprocal Rank Fusion
        fused = self._reciprocal_rank_fusion(dense_results, sparse_results)

        logger.info(
            "Hybrid search: query='%s' → dense=%d, sparse=%d, fused=%d results",
            query[:60],
            len(dense_results),
            len(sparse_results),
            len(fused),
        )

        return fused[:top_k]

    # ── RRF ──────────────────────────────────────────────────

    def _reciprocal_rank_fusion(
        self,
        dense_results: list[tuple[Chunk, float]],
        sparse_results: list[tuple[Chunk, float]],
    ) -> list[RetrievalResult]:
        """
        Merge dense and sparse results using weighted Reciprocal Rank Fusion.

        RRF score for document d:
            score(d) = w_dense / (k + rank_dense(d)) + w_sparse / (k + rank_sparse(d))

        where k is the smoothing constant (default 60).

        Args:
            dense_results: Results from FAISS search.
            sparse_results: Results from BM25 search.

        Returns:
            Merged and re-sorted list of RetrievalResult.
        """
        results_by_id: dict[int, RetrievalResult] = {}

        # Process dense results
        for rank, (chunk, score) in enumerate(dense_results, start=1):
            if chunk.chunk_id not in results_by_id:
                results_by_id[chunk.chunk_id] = RetrievalResult(chunk=chunk)
            result = results_by_id[chunk.chunk_id]
            result.dense_score = score
            result.dense_rank = rank
            result.fused_score += self.dense_weight / (self.rrf_k + rank)

        # Process sparse results
        for rank, (chunk, score) in enumerate(sparse_results, start=1):
            if chunk.chunk_id not in results_by_id:
                results_by_id[chunk.chunk_id] = RetrievalResult(chunk=chunk)
            result = results_by_id[chunk.chunk_id]
            result.sparse_score = score
            result.sparse_rank = rank
            result.fused_score += self.sparse_weight / (self.rrf_k + rank)

        # Sort by fused score descending
        fused = sorted(results_by_id.values(), key=lambda r: r.fused_score, reverse=True)

        return fused
