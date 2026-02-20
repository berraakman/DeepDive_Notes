"""
Transcription service — convert audio to timestamped text using OpenAI Whisper.

Note: The `openai-whisper` package is imported lazily so the server can start
even when Whisper is not installed (e.g. for development or when using an
external transcription API instead).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.models.schemas import TranscriptSegment
from app.utils.logger import logger


class TranscriptionService:
    """Transcribe audio files using the local Whisper model."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._model: Any = None

    @property
    def model(self) -> Any:
        """Lazy-load the Whisper model on first use."""
        if self._model is None:
            try:
                import whisper
            except ImportError as exc:
                raise RuntimeError(
                    "openai-whisper is not installed. "
                    "Install it with: pip install openai-whisper"
                ) from exc
            logger.info("Loading Whisper model: %s", self.settings.whisper_model)
            self._model = whisper.load_model(self.settings.whisper_model)
            logger.info("Whisper model loaded successfully.")
        return self._model

    def transcribe(self, audio_path: Path) -> list[TranscriptSegment]:
        """
        Transcribe an audio file into timestamped segments.

        Args:
            audio_path: Path to the audio file (.mp3, .mp4, .wav, etc.).

        Returns:
            List of TranscriptSegment with start/end times and text.

        Raises:
            FileNotFoundError: If audio_path does not exist.
            RuntimeError: If transcription fails.
        """
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        logger.info("Starting transcription: %s", audio_path.name)

        try:
            result = self.model.transcribe(
                str(audio_path),
                verbose=False,
                word_timestamps=False,
            )
        except Exception as exc:
            logger.error("Transcription failed: %s", exc)
            raise RuntimeError(f"Transcription failed: {exc}") from exc

        segments: list[TranscriptSegment] = []
        for seg in result.get("segments", []):
            segments.append(
                TranscriptSegment(
                    start=round(seg["start"], 2),
                    end=round(seg["end"], 2),
                    text=seg["text"].strip(),
                )
            )

        logger.info(
            "Transcription complete: %d segments, %.1f min of audio.",
            len(segments),
            (segments[-1].end if segments else 0) / 60,
        )

        return segments

    def save_transcript(self, video_id: str, segments: list[TranscriptSegment]) -> Path:
        """
        Persist transcript segments to a JSON file.

        Args:
            video_id: Unique video identifier.
            segments: List of transcript segments.

        Returns:
            Path to the saved JSON file.
        """
        self.settings.ensure_directories()
        out_path = self.settings.transcripts_dir / f"{video_id}.json"
        data = [seg.model_dump() for seg in segments]
        out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Transcript saved: %s", out_path)
        return out_path

    def load_transcript(self, video_id: str) -> list[TranscriptSegment] | None:
        """
        Load a previously saved transcript.

        Args:
            video_id: Unique video identifier.

        Returns:
            List of TranscriptSegment if exists, else None.
        """
        path = self.settings.transcripts_dir / f"{video_id}.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return [TranscriptSegment(**s) for s in data]
