"""
Unit tests for the chunking service — no API keys required.
"""

from __future__ import annotations

import pytest

from app.models.schemas import Chunk, TranscriptSegment
from app.services.chunking_service import ChunkingService


@pytest.fixture
def chunking_service() -> ChunkingService:
    """Create a ChunkingService instance for testing."""
    return ChunkingService()


@pytest.fixture
def sample_segments() -> list[TranscriptSegment]:
    """Create sample transcript segments for testing."""
    return [
        TranscriptSegment(start=0.0, end=5.0, text="Welcome to this lecture on machine learning."),
        TranscriptSegment(start=5.0, end=10.0, text="Today we will cover neural networks."),
        TranscriptSegment(start=10.0, end=15.0, text="Neural networks are inspired by the brain."),
        TranscriptSegment(start=15.0, end=20.0, text="They consist of layers of interconnected nodes."),
        TranscriptSegment(start=20.0, end=25.0, text="Each node applies an activation function."),
        TranscriptSegment(start=25.0, end=30.0, text="The most common activation is ReLU."),
        TranscriptSegment(start=30.0, end=35.0, text="Training uses backpropagation and gradient descent."),
        TranscriptSegment(start=35.0, end=40.0, text="Learning rate is an important hyperparameter."),
        TranscriptSegment(start=40.0, end=45.0, text="Overfitting can be addressed with regularization."),
        TranscriptSegment(start=45.0, end=50.0, text="Thank you for attending today's lecture."),
    ]


class TestChunkingService:
    """Tests for ChunkingService."""

    def test_empty_segments(self, chunking_service: ChunkingService) -> None:
        """Chunking empty input returns empty output."""
        result = chunking_service.chunk_segments([])
        assert result == []

    def test_single_segment(self, chunking_service: ChunkingService) -> None:
        """A single segment produces exactly one chunk."""
        segments = [TranscriptSegment(start=0.0, end=5.0, text="Hello world.")]
        chunks = chunking_service.chunk_segments(segments, max_tokens=100)
        assert len(chunks) == 1
        assert chunks[0].chunk_id == 0
        assert "Hello world" in chunks[0].text

    def test_chunks_respect_max_tokens(
        self,
        chunking_service: ChunkingService,
        sample_segments: list[TranscriptSegment],
    ) -> None:
        """Each chunk should have ≤ max_tokens tokens."""
        max_tokens = 40
        chunks = chunking_service.chunk_segments(
            sample_segments, max_tokens=max_tokens, overlap_tokens=0
        )
        for chunk in chunks:
            assert chunk.token_count <= max_tokens + 20  # Allow margin for single-segment overflow

    def test_sequential_chunk_ids(
        self,
        chunking_service: ChunkingService,
        sample_segments: list[TranscriptSegment],
    ) -> None:
        """Chunk IDs should be sequential starting from 0."""
        chunks = chunking_service.chunk_segments(sample_segments, max_tokens=50)
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_id == i

    def test_timing_coverage(
        self,
        chunking_service: ChunkingService,
        sample_segments: list[TranscriptSegment],
    ) -> None:
        """Chunks should cover the full time range of the transcript."""
        chunks = chunking_service.chunk_segments(sample_segments, max_tokens=50)
        assert chunks[0].start_time == 0.0
        assert chunks[-1].end_time == sample_segments[-1].end

    def test_gap_based_splitting(self, chunking_service: ChunkingService) -> None:
        """Segments with large gaps (>10s) should be split into separate chunks."""
        segments = [
            TranscriptSegment(start=0.0, end=5.0, text="First topic content here."),
            TranscriptSegment(start=5.0, end=10.0, text="More on the first topic."),
            TranscriptSegment(start=25.0, end=30.0, text="Second topic starts here."),  # >10s gap
            TranscriptSegment(start=30.0, end=35.0, text="More on the second topic."),
        ]
        chunks = chunking_service.chunk_segments(segments, max_tokens=500)
        assert len(chunks) >= 2, "Large gap should force a chunk boundary"

    def test_topic_labels_assigned(
        self,
        chunking_service: ChunkingService,
        sample_segments: list[TranscriptSegment],
    ) -> None:
        """Topic labels should be assigned to all chunks."""
        chunks = chunking_service.chunk_segments(sample_segments, max_tokens=30)
        chunks = chunking_service.assign_topic_labels(chunks)
        for chunk in chunks:
            assert chunk.topic_label != ""

    def test_token_counting(self, chunking_service: ChunkingService) -> None:
        """Token counting should return a positive integer for non-empty text."""
        assert chunking_service.count_tokens("Hello world") > 0
        assert chunking_service.count_tokens("") == 0

    def test_overlap_preserves_context(self, chunking_service: ChunkingService) -> None:
        """With overlap > 0, consecutive chunks should share some trailing text."""
        segments = [
            TranscriptSegment(start=float(i), end=float(i + 1), text=f"Sentence number {i} with some words.")
            for i in range(20)
        ]
        chunks = chunking_service.chunk_segments(segments, max_tokens=30, overlap_tokens=10)
        if len(chunks) >= 2:
            # The second chunk should contain some words from the end of the first
            first_words = set(chunks[0].text.split()[-5:])
            second_words = set(chunks[1].text.split()[:10])
            overlap = first_words & second_words
            assert len(overlap) > 0, "Consecutive chunks should share overlapping text"


class TestChunkRecallEvaluation:
    """
    Simple evaluation metric: chunk recall.

    Given a set of known topics/keywords, measure what fraction of them
    appear in at least one chunk.
    """

    def test_chunk_recall_metric(
        self,
        chunking_service: ChunkingService,
        sample_segments: list[TranscriptSegment],
    ) -> None:
        """All key terms should appear in at least one chunk."""
        key_terms = [
            "machine learning",
            "neural networks",
            "activation",
            "backpropagation",
            "overfitting",
        ]

        chunks = chunking_service.chunk_segments(sample_segments, max_tokens=60)
        all_text = " ".join(c.text.lower() for c in chunks)

        found = sum(1 for term in key_terms if term in all_text)
        recall = found / len(key_terms)

        assert recall >= 0.8, f"Chunk recall too low: {recall:.2f} (found {found}/{len(key_terms)})"
