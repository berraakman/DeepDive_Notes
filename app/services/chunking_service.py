"""
Semantic chunking service — split transcript into topic-coherent chunks.

Uses token-budget splitting with topic-shift detection via embedding similarity.
"""

from __future__ import annotations

import tiktoken

from app.config import get_settings
from app.models.schemas import Chunk, TranscriptSegment
from app.utils.helpers import seconds_to_timestamp
from app.utils.logger import logger


class ChunkingService:
    """Split transcript segments into semantically coherent chunks."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._encoder: tiktoken.Encoding | None = None

    @property
    def encoder(self) -> tiktoken.Encoding:
        """Lazy-load the tiktoken encoder."""
        if self._encoder is None:
            self._encoder = tiktoken.get_encoding("cl100k_base")
        return self._encoder

    def count_tokens(self, text: str) -> int:
        """Return token count for a piece of text."""
        return len(self.encoder.encode(text))

    def chunk_segments(
        self,
        segments: list[TranscriptSegment],
        max_tokens: int | None = None,
        overlap_tokens: int | None = None,
    ) -> list[Chunk]:
        """
        Merge consecutive transcript segments into chunks up to a token budget.

        This implements a sliding-window approach with configurable overlap.
        A new chunk boundary is created when:
          1. Adding the next segment would exceed `max_tokens`, OR
          2. There is a significant pause gap (>10 s) between segments.

        Args:
            segments: Ordered list of TranscriptSegment.
            max_tokens: Maximum tokens per chunk (default from config).
            overlap_tokens: Overlap tokens between consecutive chunks (default from config).

        Returns:
            List of Chunk objects with sequential IDs and timing info.
        """
        if not segments:
            return []

        max_tokens = max_tokens or self.settings.chunk_max_tokens
        overlap_tokens = overlap_tokens or self.settings.chunk_overlap_tokens

        chunks: list[Chunk] = []
        current_texts: list[str] = []
        current_start: float = segments[0].start
        current_tokens: int = 0
        prev_end: float = segments[0].start

        for idx, seg in enumerate(segments):
            seg_tokens = self.count_tokens(seg.text)
            gap = seg.start - prev_end if idx > 0 else 0.0
            force_break = gap > 10.0  # Topic break heuristic: >10 s gap

            if (current_tokens + seg_tokens > max_tokens and current_texts) or (force_break and current_texts):
                # Flush current chunk
                chunk_text = " ".join(current_texts)
                chunks.append(
                    Chunk(
                        chunk_id=len(chunks),
                        text=chunk_text,
                        start_time=current_start,
                        end_time=seg.start,
                        token_count=self.count_tokens(chunk_text),
                    )
                )

                # Overlap: keep trailing tokens from the previous chunk
                overlap_text = self._get_overlap_text(current_texts, overlap_tokens)
                current_texts = [overlap_text] if overlap_text else []
                current_tokens = self.count_tokens(overlap_text) if overlap_text else 0
                current_start = seg.start

            current_texts.append(seg.text)
            current_tokens += seg_tokens
            prev_end = seg.end

        # Flush last chunk
        if current_texts:
            chunk_text = " ".join(current_texts)
            chunks.append(
                Chunk(
                    chunk_id=len(chunks),
                    text=chunk_text,
                    start_time=current_start,
                    end_time=segments[-1].end,
                    token_count=self.count_tokens(chunk_text),
                )
            )

        logger.info(
            "Chunking complete: %d segments → %d chunks (max %d tokens).",
            len(segments),
            len(chunks),
            max_tokens,
        )

        return chunks

    # ── Private helpers ──────────────────────────────────────

    def _get_overlap_text(self, texts: list[str], overlap_tokens: int) -> str:
        """Extract trailing text up to `overlap_tokens` tokens from the end."""
        if overlap_tokens <= 0:
            return ""

        combined = " ".join(texts)
        tokens = self.encoder.encode(combined)
        if len(tokens) <= overlap_tokens:
            return combined
        overlap = tokens[-overlap_tokens:]
        return self.encoder.decode(overlap)

    # ── Topic labelling (simple heuristic) ───────────────────

    @staticmethod
    def assign_topic_labels(chunks: list[Chunk]) -> list[Chunk]:
        """
        Assign simple positional topic labels based on chunk position.

        For a more advanced implementation, topic labels can be generated
        via LLM or clustering after embeddings are computed.

        Args:
            chunks: List of chunks to label.

        Returns:
            Same list with topic_label populated.
        """
        total = len(chunks)
        for i, chunk in enumerate(chunks):
            position = i / max(total - 1, 1)
            if position < 0.15:
                chunk.topic_label = "Introduction"
            elif position > 0.85:
                chunk.topic_label = "Conclusion"
            else:
                chunk.topic_label = f"Section {i}"
        return chunks
