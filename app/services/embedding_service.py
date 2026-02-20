"""
Embedding service — embed transcript chunks and manage FAISS indexes.
"""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
from openai import OpenAI

from app.config import get_settings
from app.models.schemas import Chunk
from app.utils.logger import logger


class EmbeddingService:
    """Compute embeddings with OpenAI and manage FAISS vector indexes."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.client = OpenAI(
            api_key=self.settings.openai_api_key,
            base_url=self.settings.embedding_base_url,
        )
        self._indexes: dict[str, faiss.IndexFlatIP] = {}
        self._chunks_store: dict[str, list[Chunk]] = {}

    # ── Embedding ────────────────────────────────────────────

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """
        Compute embeddings for a list of texts using the OpenAI API.

        Args:
            texts: List of text strings to embed.

        Returns:
            NumPy array of shape (len(texts), embedding_dimension).
        """
        # OpenAI allows max 2048 items per request; batch if needed
        all_embeddings: list[list[float]] = []
        batch_size = 512

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = self.client.embeddings.create(
                model=self.settings.embedding_model,
                input=batch,
            )
            all_embeddings.extend([d.embedding for d in response.data])

        arr = np.array(all_embeddings, dtype=np.float32)
        # L2-normalize for cosine similarity via inner product
        faiss.normalize_L2(arr)
        return arr

    # ── Index lifecycle ──────────────────────────────────────

    def build_index(self, video_id: str, chunks: list[Chunk]) -> None:
        """
        Build a FAISS index from chunk embeddings and persist to disk.

        Args:
            video_id: Unique video identifier.
            chunks: List of chunks to index.
        """
        texts = [c.text for c in chunks]
        logger.info("Embedding %d chunks for video %s …", len(texts), video_id)
        vectors = self.embed_texts(texts)

        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)  # Inner product (cosine after normalization)
        index.add(vectors)

        self._indexes[video_id] = index
        self._chunks_store[video_id] = chunks

        # Persist
        self._save_index(video_id, index, chunks)

        logger.info("FAISS index built: %d vectors, dim=%d", index.ntotal, dim)

    def search(
        self,
        video_id: str,
        query: str,
        top_k: int | None = None,
    ) -> list[tuple[Chunk, float]]:
        """
        Search the FAISS index for the top-k most relevant chunks.

        Args:
            video_id: Video identifier.
            query: User query string.
            top_k: Number of results (default from config).

        Returns:
            List of (Chunk, score) tuples, highest score first.
        """
        top_k = top_k or self.settings.rag_top_k
        index, chunks = self._get_index(video_id)

        query_vec = self.embed_texts([query])
        distances, indices = index.search(query_vec, min(top_k, index.ntotal))

        results: list[tuple[Chunk, float]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue
            results.append((chunks[idx], float(dist)))

        return results

    # ── Persistence ──────────────────────────────────────────

    def _save_index(self, video_id: str, index: faiss.IndexFlatIP, chunks: list[Chunk]) -> None:
        """Save FAISS index and chunk metadata to disk."""
        self.settings.ensure_directories()
        index_dir = self.settings.faiss_dir / video_id
        index_dir.mkdir(parents=True, exist_ok=True)

        faiss.write_index(index, str(index_dir / "index.faiss"))

        meta = [c.model_dump() for c in chunks]
        (index_dir / "chunks.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logger.info("FAISS index saved: %s", index_dir)

    def _load_index(self, video_id: str) -> tuple[faiss.IndexFlatIP, list[Chunk]] | None:
        """Load a FAISS index from disk if it exists."""
        index_dir = self.settings.faiss_dir / video_id
        index_path = index_dir / "index.faiss"
        chunks_path = index_dir / "chunks.json"

        if not index_path.exists() or not chunks_path.exists():
            return None

        index = faiss.read_index(str(index_path))
        data = json.loads(chunks_path.read_text(encoding="utf-8"))
        chunks = [Chunk(**d) for d in data]

        logger.info("Loaded FAISS index from disk: %s (%d vectors)", video_id, index.ntotal)
        return index, chunks

    def _get_index(self, video_id: str) -> tuple[faiss.IndexFlatIP, list[Chunk]]:
        """Retrieve index from cache or disk."""
        if video_id in self._indexes:
            return self._indexes[video_id], self._chunks_store[video_id]

        result = self._load_index(video_id)
        if result is None:
            raise ValueError(f"No FAISS index found for video: {video_id}")

        index, chunks = result
        self._indexes[video_id] = index
        self._chunks_store[video_id] = chunks
        return index, chunks
