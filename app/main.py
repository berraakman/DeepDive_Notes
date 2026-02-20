"""
FastAPI application factory — entry point for the Deep-Dive Video Note Taker API.
"""

import os

# Fix SIGSEGV crash: PyTorch and FAISS both load their own libomp.dylib on macOS ARM64.
# These must be set BEFORE importing any library that loads OpenMP.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import get_settings
from app.utils.logger import logger


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan — startup / shutdown hooks."""
    settings = get_settings()
    settings.ensure_directories()
    logger.info(
        "Deep-Dive Video Note Taker API starting — LLM: %s, Whisper: %s",
        settings.llm_model,
        settings.whisper_model,
    )
    yield
    logger.info("Deep-Dive Video Note Taker API shutting down.")


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title="Deep-Dive Video Note Taker",
        description=(
            "Convert long videos into structured notes, key timestamps, "
            "action items, and a searchable Q&A interface."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    # CORS — allow Streamlit frontend
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include routes
    app.include_router(router, prefix="/api/v1")

    @app.get("/health", tags=["System"])
    async def health_check() -> dict[str, str]:
        """Health check endpoint."""
        return {"status": "ok", "service": "deep-dive-video-note-taker"}

    return app


# ── Uvicorn entry point ─────────────────────────────────────

app = create_app()

if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )
