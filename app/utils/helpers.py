"""
Miscellaneous helper utilities.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path


def seconds_to_timestamp(seconds: float) -> str:
    """
    Convert seconds to a human-readable timestamp string.

    Args:
        seconds: Time in seconds.

    Returns:
        Formatted string like '01:23:45' or '03:21'.
    """
    seconds = max(0.0, seconds)
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)

    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def timestamp_to_seconds(timestamp: str) -> float:
    """
    Convert a timestamp string (MM:SS or HH:MM:SS) back to seconds.

    Args:
        timestamp: Timestamp string.

    Returns:
        Total seconds as float.
    """
    parts = timestamp.strip().split(":")
    parts = [float(p) for p in parts]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0] if parts else 0.0


def file_hash(path: Path) -> str:
    """
    Compute SHA-256 hash of a file (used for caching / dedup).

    Args:
        path: Path to the file.

    Returns:
        Hex-encoded SHA-256 digest.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            h.update(block)
    return h.hexdigest()


def safe_filename(raw: str, max_length: int = 80) -> str:
    """
    Sanitize a string into a safe filename.

    Args:
        raw: Raw string (e.g. video title).
        max_length: Maximum filename length.

    Returns:
        Filesystem-safe string.
    """
    cleaned = re.sub(r"[^\w\s-]", "", raw)
    cleaned = re.sub(r"[\s]+", "_", cleaned).strip("_")
    return cleaned[:max_length] if cleaned else "untitled"


def truncate_text(text: str, max_chars: int = 500) -> str:
    """
    Truncate text to a maximum character count, appending '…' if truncated.

    Args:
        text: Input text.
        max_chars: Maximum character length.

    Returns:
        Possibly truncated text.
    """
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1] + "…"
