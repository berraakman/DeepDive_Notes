"""
Application configuration — loaded from environment variables / .env file.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the Deep-Dive Video Note Taker."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── API Provider ─────────────────────────────────────────
    openai_api_key: str = "ollama"  # Use "ollama" for local Ollama
    llm_base_url: str = "http://localhost:11434/v1"  # Ollama default
    embedding_base_url: str = "http://localhost:11434/v1"  # Ollama default

    # ── Whisper ─────────────────────────────────────────────
    whisper_model: str = "base"

    # ── LLM ─────────────────────────────────────────────────
    llm_model: str = "gpt-oss:120b-cloud"  # Ollama model name
    llm_temperature: float = 0.3
    llm_max_tokens: int = 4096

    # ── Embeddings ──────────────────────────────────────────
    embedding_model: str = "nomic-embed-text"  # Ollama embedding model
    embedding_dimension: int = 768  # nomic-embed-text dimension

    # ── Paths ───────────────────────────────────────────────
    data_dir: str = "data"
    faiss_index_dir: str = "data/faiss_indexes"

    # ── Chunking ────────────────────────────────────────────
    chunk_max_tokens: int = 500
    chunk_overlap_tokens: int = 50

    # ── RAG ─────────────────────────────────────────────────
    rag_top_k: int = 5

    # ── Server ──────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"

    # ── Derived helpers ─────────────────────────────────────
    @property
    def audio_dir(self) -> Path:
        return Path(self.data_dir) / "audio"

    @property
    def transcripts_dir(self) -> Path:
        return Path(self.data_dir) / "transcripts"

    @property
    def faiss_dir(self) -> Path:
        return Path(self.faiss_index_dir)

    @property
    def cache_dir(self) -> Path:
        return Path(self.data_dir) / "cache"

    def ensure_directories(self) -> None:
        """Create all required runtime directories."""
        for d in (self.audio_dir, self.transcripts_dir, self.faiss_dir, self.cache_dir):
            d.mkdir(parents=True, exist_ok=True)


# ── Singleton ───────────────────────────────────────────────
_settings: Settings | None = None


def get_settings() -> Settings:
    """Return cached application settings (singleton)."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
