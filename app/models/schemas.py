"""
Pydantic schemas — request / response models used across the application.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ── Enums ────────────────────────────────────────────────────

class ProcessingStatus(str, Enum):
    """Processing pipeline status."""
    PENDING = "pending"
    TRANSCRIBING = "transcribing"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    COMPLETED = "completed"
    FAILED = "failed"


class ActionItemType(str, Enum):
    """Category of an extracted action item."""
    TASK = "task"
    RECOMMENDATION = "recommendation"
    FOLLOW_UP = "follow_up"
    RESOURCE = "resource"


# ── Core Data Models ─────────────────────────────────────────

class TranscriptSegment(BaseModel):
    """A single timestamped segment from Whisper output."""
    start: float = Field(..., description="Start time in seconds")
    end: float = Field(..., description="End time in seconds")
    text: str = Field(..., description="Transcribed text")


class Chunk(BaseModel):
    """A semantically coherent chunk of transcript text."""
    chunk_id: int = Field(..., description="Sequential chunk identifier")
    text: str = Field(..., description="Chunk text content")
    start_time: float = Field(..., description="Start time in seconds")
    end_time: float = Field(..., description="End time in seconds")
    topic_label: str = Field(default="", description="Auto-detected topic label")
    token_count: int = Field(default=0, description="Number of tokens in chunk")


# ── Notes Models ─────────────────────────────────────────────

class NoteSection(BaseModel):
    """A single section in the structured notes."""
    title: str = Field(..., description="Section heading")
    timestamp: str = Field(default="", description="Approximate timestamp (e.g. '03:21')")
    bullet_points: list[str] = Field(default_factory=list, description="Key insights")


class KeyTimestamp(BaseModel):
    """Timestamped key topic."""
    timestamp: str
    topic: str


class StructuredNotes(BaseModel):
    """Hierarchical structured summary of the video."""
    video_title: str = Field(default="Untitled Video", description="Video or lecture title")
    overall_summary: str = Field(default="", description="High-level summary paragraph")
    sections: list[NoteSection] = Field(default_factory=list, description="Topic sections")
    key_timestamps: list[KeyTimestamp] = Field(
        default_factory=list,
        description="List of key timestamp topics",
    )


# ── Action Items ─────────────────────────────────────────────

class ActionItem(BaseModel):
    """A single extracted action item."""
    type: ActionItemType
    description: str
    timestamp: str = Field(default="", description="Relevant timestamp")
    priority: str = Field(default="medium", description="low | medium | high")


class ActionItemsResponse(BaseModel):
    """Response wrapper for action items."""
    video_id: str
    action_items: list[ActionItem] = Field(default_factory=list)


# ── RAG Q&A ──────────────────────────────────────────────────

class Citation(BaseModel):
    """A single citation linking an answer claim to a transcript segment."""
    timestamp: str = Field(..., description="Timestamp range e.g. '02:30-05:12'")
    quote: str = Field(default="", description="Verbatim or paraphrased excerpt from transcript")
    score: float = Field(default=0.0, description="Retrieval relevance score (0-1)")


class QARequest(BaseModel):
    """Question from the user for RAG Q&A."""
    video_id: str = Field(..., description="Identifier of the processed video")
    question: str = Field(..., description="User question")


class QAResponse(BaseModel):
    """Answer with structured citations and confidence score."""
    question: str
    answer: str
    citations: list[Citation] = Field(
        default_factory=list,
        description="Structured citations with timestamps, quotes, and scores",
    )
    confidence: float = Field(
        default=0.0,
        description="Overall answer confidence (0.0-1.0) based on retrieval quality",
    )


# ── API Request / Response ───────────────────────────────────

class UploadRequest(BaseModel):
    """Request body for YouTube URL upload."""
    youtube_url: str = Field(..., description="YouTube video URL")


class UploadResponse(BaseModel):
    """Response after uploading / registering a video."""
    video_id: str
    message: str
    status: ProcessingStatus = ProcessingStatus.PENDING


class ProcessRequest(BaseModel):
    """Request to start processing a video."""
    video_id: str


class ProcessResponse(BaseModel):
    """Processing result."""
    video_id: str
    status: ProcessingStatus
    message: str
    segment_count: int = 0
    chunk_count: int = 0


class SummaryResponse(BaseModel):
    """Response wrapper for structured notes."""
    video_id: str
    notes: StructuredNotes


class ErrorResponse(BaseModel):
    """Standard error envelope."""
    detail: str
    error_code: Optional[str] = None
