"""
FastAPI route definitions — all REST endpoints for the Deep-Dive Video Note Taker.
"""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.models.schemas import (
    ActionItem,
    ActionItemsResponse,
    ProcessingStatus,
    ProcessRequest,
    ProcessResponse,
    QARequest,
    QAResponse,
    SummaryResponse,
    UploadRequest,
    UploadResponse,
)
from app.services.action_items_service import ActionItemsService
from app.services.cache_service import CacheService
from app.services.chunking_service import ChunkingService
from app.services.embedding_service import EmbeddingService
from app.services.hybrid_retrieval_service import HybridRetrievalService
from app.services.notes_service import NotesService
from app.services.rag_service import RAGService
from app.services.transcription_service import TranscriptionService
from app.services.video_service import VideoService
from app.utils.logger import logger

router = APIRouter()

# ── Service singletons ──────────────────────────────────────

video_service = VideoService()
transcription_service = TranscriptionService()
chunking_service = ChunkingService()
embedding_service = EmbeddingService()
hybrid_service = HybridRetrievalService(embedding_service=embedding_service)
notes_service = NotesService()
action_items_service = ActionItemsService()
rag_service = RAGService(
    embedding_service=embedding_service,
    hybrid_service=hybrid_service,
)
cache_service = CacheService()


# ── /upload ──────────────────────────────────────────────────

@router.post("/upload", response_model=UploadResponse, tags=["Ingest"])
async def upload_video(
    youtube_url: str | None = None,
    file: UploadFile | None = File(None),
) -> UploadResponse:
    """
    Upload a video for processing.

    Accepts either a YouTube URL (as a query param) or a local file upload.
    Returns a `video_id` to use in subsequent requests.
    """
    try:
        if youtube_url:
            video_id, audio_path = video_service.download_youtube_audio(youtube_url)
            logger.info("YouTube video uploaded: %s → %s", youtube_url, video_id)
        elif file:
            video_id, audio_path = video_service.save_uploaded_file(
                file.file, file.filename or "uploaded.mp4"
            )
            logger.info("Local file uploaded: %s → %s", file.filename, video_id)
        else:
            raise HTTPException(
                status_code=400,
                detail="Provide either 'youtube_url' or upload a file.",
            )

        return UploadResponse(
            video_id=video_id,
            message="Video uploaded successfully. Call /process to start processing.",
            status=ProcessingStatus.PENDING,
        )

    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ── /process ─────────────────────────────────────────────────

@router.post("/process", response_model=ProcessResponse, tags=["Processing"])
async def process_video(request: ProcessRequest) -> ProcessResponse:
    """
    Process a previously uploaded video:
    1. Transcribe audio with Whisper
    2. Chunk transcript semantically
    3. Embed chunks and build FAISS index
    """
    video_id = request.video_id

    # Check audio exists
    audio_path = video_service.get_audio_path(video_id)
    if audio_path is None:
        raise HTTPException(
            status_code=404,
            detail=f"No audio found for video_id: {video_id}",
        )

    try:
        # 1. Transcribe (or load from cache)
        segments = transcription_service.load_transcript(video_id)
        if segments is None:
            segments = transcription_service.transcribe(audio_path)
            transcription_service.save_transcript(video_id, segments)
            logger.info("Transcription complete: %d segments", len(segments))
        else:
            logger.info("Loaded cached transcript: %d segments", len(segments))

        # 2. Chunk
        chunks = chunking_service.chunk_segments(segments)
        chunks = chunking_service.assign_topic_labels(chunks)
        logger.info("Chunking complete: %d chunks", len(chunks))

        # 3. Embed + FAISS index
        embedding_service.build_index(video_id, chunks)
        logger.info("FAISS index built for %s", video_id)

        # 4. Build BM25 sparse index (for hybrid retrieval)
        hybrid_service.build_bm25_index(video_id, chunks)
        logger.info("BM25 index built for %s", video_id)

        return ProcessResponse(
            video_id=video_id,
            status=ProcessingStatus.COMPLETED,
            message="Processing complete. You can now request /summary, /action-items, or /ask.",
            segment_count=len(segments),
            chunk_count=len(chunks),
        )

    except Exception as exc:
        logger.error("Processing failed for %s: %s", video_id, exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ── /summary ─────────────────────────────────────────────────

@router.get("/summary", response_model=SummaryResponse, tags=["Analysis"])
async def get_summary(
    video_id: str,
    language: str = "original",
) -> SummaryResponse:
    """
    Generate or return cached structured notes for a video.
    """
    # Check cache (language-aware)
    # Ideally we should modify CacheService, but appending to video_id works if it's just a file key.
    cache_key = f"{video_id}_{language}"
    
    cached = cache_service.get("notes", cache_key)
    if cached:
        from app.models.schemas import StructuredNotes
        # If cache key was different, we need to ensure the response uses original video_id
        return SummaryResponse(video_id=video_id, notes=StructuredNotes(**cached))

    # Load transcript (using original video_id)
    segments = transcription_service.load_transcript(video_id)
    if segments is None:
        raise HTTPException(
            status_code=404,
            detail=f"No transcript found for video_id: {video_id}. Call /process first.",
        )

    title = video_service.get_video_title(video_id)
    # Generate with language option
    notes = notes_service.generate_notes(
        segments,
        video_title=title,
        language=language,
    )

    # Cache result
    cache_service.set("notes", cache_key, notes.model_dump())

    return SummaryResponse(video_id=video_id, notes=notes)


# ── /action-items ────────────────────────────────────────────

@router.get("/action-items", response_model=ActionItemsResponse, tags=["Analysis"])
async def get_action_items(video_id: str) -> ActionItemsResponse:
    """
    Extract or return cached action items for a video.
    """
    # Check cache
    cached = cache_service.get("action_items", video_id)
    if cached:
        items = [ActionItem(**i) for i in cached]
        return ActionItemsResponse(video_id=video_id, action_items=items)

    # Load transcript
    segments = transcription_service.load_transcript(video_id)
    if segments is None:
        raise HTTPException(
            status_code=404,
            detail=f"No transcript found for video_id: {video_id}. Call /process first.",
        )

    items = action_items_service.extract_action_items(segments)

    # Cache result
    cache_service.set("action_items", video_id, [i.model_dump() for i in items])

    return ActionItemsResponse(video_id=video_id, action_items=items)


# ── /ask ─────────────────────────────────────────────────────

@router.post("/ask", response_model=QAResponse, tags=["Q&A"])
async def ask_question(request: QARequest) -> QAResponse:
    """
    Ask a question about a processed video using RAG.
    """
    try:
        response = rag_service.ask(request.video_id, request.question)
        return response
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Q&A failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
