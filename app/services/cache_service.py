"""
Simple disk-based caching service — avoids re-processing transcripts,
notes, and action items for the same video.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.utils.logger import logger


class CacheService:
    """Disk-based JSON cache keyed by content hash."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.settings.ensure_directories()

    @staticmethod
    def _make_key(namespace: str, identifier: str) -> str:
        """Create a deterministic cache key."""
        raw = f"{namespace}:{identifier}"
        return hashlib.sha256(raw.encode()).hexdigest()[:24]

    def _cache_path(self, key: str) -> Path:
        """Return the file path for a cache key."""
        return self.settings.cache_dir / f"{key}.json"

    def get(self, namespace: str, identifier: str) -> Any | None:
        """
        Retrieve a cached value.

        Args:
            namespace: Cache namespace (e.g. 'notes', 'action_items').
            identifier: Unique identifier (e.g. video_id).

        Returns:
            Cached data if present, else None.
        """
        key = self._make_key(namespace, identifier)
        path = self._cache_path(key)

        if not path.exists():
            return None

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            logger.debug("Cache HIT: %s/%s", namespace, identifier)
            return data
        except (json.JSONDecodeError, OSError):
            logger.warning("Cache read error for %s/%s", namespace, identifier)
            return None

    def set(self, namespace: str, identifier: str, value: Any) -> None:
        """
        Store a value in the cache.

        Args:
            namespace: Cache namespace.
            identifier: Unique identifier.
            value: JSON-serializable data.
        """
        key = self._make_key(namespace, identifier)
        path = self._cache_path(key)

        try:
            path.write_text(
                json.dumps(value, indent=2, ensure_ascii=False, default=str),
                encoding="utf-8",
            )
            logger.debug("Cache SET: %s/%s", namespace, identifier)
        except OSError as exc:
            logger.warning("Cache write error for %s/%s: %s", namespace, identifier, exc)

    def invalidate(self, namespace: str, identifier: str) -> bool:
        """
        Remove a cached entry.

        Args:
            namespace: Cache namespace.
            identifier: Unique identifier.

        Returns:
            True if entry was removed, False if not found.
        """
        key = self._make_key(namespace, identifier)
        path = self._cache_path(key)

        if path.exists():
            path.unlink()
            logger.debug("Cache INVALIDATED: %s/%s", namespace, identifier)
            return True
        return False
