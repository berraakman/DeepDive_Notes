"""
Video ingestion service — download YouTube audio or accept local uploads.

Requires:
    - yt-dlp (pip install yt-dlp)
    - ffmpeg available on PATH
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import BinaryIO

import yt_dlp

from app.config import get_settings
from app.utils.helpers import safe_filename
from app.utils.logger import logger


class VideoService:
    """Handle video ingestion from YouTube URLs and local file uploads."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.settings.ensure_directories()

    # ── YouTube ──────────────────────────────────────────────

    def download_youtube_audio(self, url: str) -> tuple[str, Path]:
        """
        Download audio track from a YouTube video.

        Args:
            url: Full YouTube URL.

        Returns:
            Tuple of (video_id, audio_file_path).

        Raises:
            RuntimeError: If download fails.
        """
        # Validate URL
        url = url.strip()
        if not url.startswith(("http://", "https://")):
            raise RuntimeError(f"Geçersiz URL: {url[:100]}")

        video_id = uuid.uuid4().hex[:12]
        output_dir = self.settings.audio_dir / video_id
        output_dir.mkdir(parents=True, exist_ok=True)

        # Strip playlist parameters from URL to avoid playlist-related issues
        clean_url = url.split("&list=")[0].split("&index=")[0]

        ydl_opts = {
            # SPEED: Grab the SMALLEST audio stream available.
            # Whisper only needs audible speech — high bitrate is wasted.
            # worstaudio picks ~48-64kbps which is ~15MB for a 1h video
            # instead of 1.14GB with bestaudio.
            "format": (
                "worstaudio[ext=m4a]/worstaudio[ext=webm]/"
                "worstaudio/worst"
            ),
            "outtmpl": str(output_dir / "audio.%(ext)s"),
            "postprocessors": [
                {
                    # Convert to mp3 16kHz mono (Whisper's native rate)
                    # This is FAST because the source is already tiny.
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "mp3",
                    "preferredquality": "48",
                }
            ],
            "noplaylist": True,
            "extract_flat": False,
            "quiet": True,
            "no_warnings": True,
            "socket_timeout": 30,
            "retries": 3,
            "hls_prefer_native": False,
            # Speed optimizations
            "concurrent_fragment_downloads": 4,
        }

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(clean_url, download=True)
                title = info.get("title", "Untitled")
                logger.info("Downloaded YouTube audio: %s → %s", title, video_id)
        except Exception as exc:
            logger.error("YouTube download failed for %s: %s", clean_url, exc)
            raise RuntimeError(f"Failed to download YouTube video: {exc}") from exc

        # Find the output audio file
        audio_files = list(output_dir.glob("audio.*"))
        if not audio_files:
            raise RuntimeError("Audio file not found after download.")

        # Validate file is not empty
        audio_path = audio_files[0]
        if audio_path.stat().st_size < 1024:
            logger.error("Downloaded audio file is too small: %d bytes", audio_path.stat().st_size)
            raise RuntimeError("Downloaded audio file is empty or corrupted.")

        # Store title mapping
        (output_dir / "title.txt").write_text(title, encoding="utf-8")

        return video_id, audio_path

    # ── Local Upload ─────────────────────────────────────────

    def save_uploaded_file(self, file: BinaryIO, filename: str) -> tuple[str, Path]:
        """
        Save an uploaded video/audio file to the data directory.

        Args:
            file: File-like binary object from the upload.
            filename: Original filename.

        Returns:
            Tuple of (video_id, saved_file_path).
        """
        video_id = uuid.uuid4().hex[:12]
        output_dir = self.settings.audio_dir / video_id
        output_dir.mkdir(parents=True, exist_ok=True)

        safe_name = safe_filename(Path(filename).stem) + Path(filename).suffix
        dest = output_dir / safe_name

        with open(dest, "wb") as out:
            shutil.copyfileobj(file, out)

        # Store title
        (output_dir / "title.txt").write_text(
            Path(filename).stem, encoding="utf-8"
        )

        logger.info("Saved uploaded file: %s → %s", filename, video_id)
        return video_id, dest

    # ── Helpers ──────────────────────────────────────────────

    def get_audio_path(self, video_id: str) -> Path | None:
        """Return the audio file path for a given video_id, or None."""
        video_dir = self.settings.audio_dir / video_id
        if not video_dir.exists():
            return None
        audio_files = list(video_dir.glob("*"))
        audio_files = [f for f in audio_files if f.suffix in (".mp3", ".mp4", ".wav", ".m4a", ".webm")]
        return audio_files[0] if audio_files else None

    def get_video_title(self, video_id: str) -> str:
        """Return the stored title for a video_id."""
        title_file = self.settings.audio_dir / video_id / "title.txt"
        if title_file.exists():
            return title_file.read_text(encoding="utf-8").strip()
        return "Untitled Video"
