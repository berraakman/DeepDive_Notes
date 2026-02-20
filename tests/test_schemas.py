"""
Unit tests for Pydantic schemas — serialization / deserialization.
"""

from __future__ import annotations

import json

import pytest

from app.models.schemas import (
    ActionItem,
    ActionItemsResponse,
    ActionItemType,
    Chunk,
    NoteSection,
    ProcessingStatus,
    QARequest,
    QAResponse,
    StructuredNotes,
    TranscriptSegment,
    UploadRequest,
    UploadResponse,
)


class TestTranscriptSegment:
    """Tests for TranscriptSegment schema."""

    def test_create(self) -> None:
        seg = TranscriptSegment(start=1.5, end=4.2, text="Hello world")
        assert seg.start == 1.5
        assert seg.end == 4.2
        assert seg.text == "Hello world"

    def test_serialization_roundtrip(self) -> None:
        seg = TranscriptSegment(start=0.0, end=5.0, text="Test")
        data = seg.model_dump()
        restored = TranscriptSegment(**data)
        assert restored == seg

    def test_json_roundtrip(self) -> None:
        seg = TranscriptSegment(start=10.0, end=15.0, text="JSON test")
        json_str = seg.model_dump_json()
        restored = TranscriptSegment.model_validate_json(json_str)
        assert restored == seg


class TestChunk:
    """Tests for Chunk schema."""

    def test_defaults(self) -> None:
        chunk = Chunk(chunk_id=0, text="Some text", start_time=0.0, end_time=5.0)
        assert chunk.topic_label == ""
        assert chunk.token_count == 0

    def test_full_fields(self) -> None:
        chunk = Chunk(
            chunk_id=3,
            text="Full chunk",
            start_time=10.0,
            end_time=20.0,
            topic_label="Introduction",
            token_count=42,
        )
        assert chunk.chunk_id == 3
        assert chunk.topic_label == "Introduction"
        assert chunk.token_count == 42


class TestStructuredNotes:
    """Tests for StructuredNotes schema."""

    def test_default_values(self) -> None:
        notes = StructuredNotes()
        assert notes.video_title == "Untitled Video"
        assert notes.sections == []
        assert notes.key_timestamps == []

    def test_with_sections(self) -> None:
        notes = StructuredNotes(
            video_title="Test Lecture",
            overall_summary="A test lecture about testing.",
            sections=[
                NoteSection(
                    title="Intro",
                    timestamp="00:00",
                    bullet_points=["Point 1", "Point 2"],
                ),
                NoteSection(
                    title="Body",
                    timestamp="05:00",
                    bullet_points=["Point 3"],
                ),
            ],
            key_timestamps=[
                {"timestamp": "00:00", "topic": "Introduction"},
                {"timestamp": "10:00", "topic": "Conclusion"},
            ],
        )
        assert len(notes.sections) == 2
        assert notes.sections[0].title == "Intro"
        assert len(notes.key_timestamps) == 2


class TestActionItem:
    """Tests for ActionItem schema."""

    def test_create(self) -> None:
        item = ActionItem(
            type=ActionItemType.TASK,
            description="Complete homework",
            timestamp="15:30",
            priority="high",
        )
        assert item.type == ActionItemType.TASK
        assert item.priority == "high"

    def test_all_types(self) -> None:
        for t in ActionItemType:
            item = ActionItem(type=t, description=f"Test {t.value}")
            assert item.type == t


class TestQAModels:
    """Tests for QA request/response schemas."""

    def test_qa_request(self) -> None:
        req = QARequest(video_id="abc123", question="What is ML?")
        assert req.video_id == "abc123"

    def test_qa_response(self) -> None:
        resp = QAResponse(
            question="What is ML?",
            answer="Machine learning is...",
            citations=[
                {"timestamp": "02:30", "excerpt": "ML is a subset of AI"},
            ],
        )
        assert len(resp.citations) == 1
        assert resp.citations[0]["timestamp"] == "02:30"


class TestAPIModels:
    """Tests for API envelope schemas."""

    def test_upload_request(self) -> None:
        req = UploadRequest(youtube_url="https://youtube.com/watch?v=test")
        assert "youtube.com" in req.youtube_url

    def test_upload_response(self) -> None:
        resp = UploadResponse(
            video_id="abc123",
            message="OK",
            status=ProcessingStatus.PENDING,
        )
        assert resp.status == ProcessingStatus.PENDING

    def test_processing_status_values(self) -> None:
        assert ProcessingStatus.COMPLETED.value == "completed"
        assert ProcessingStatus.FAILED.value == "failed"
