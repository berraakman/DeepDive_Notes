"""
Structured logging configuration.
"""

import logging
import sys

from app.config import get_settings


def setup_logger(name: str = "deepdive") -> logging.Logger:
    """
    Create and return a configured logger instance.

    Args:
        name: Logger name (defaults to 'deepdive').

    Returns:
        Configured Logger with stream handler.
    """
    settings = get_settings()

    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logger.level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    return logger


# Convenience singleton
logger = setup_logger()
