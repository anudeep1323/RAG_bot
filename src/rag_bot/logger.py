"""
Logging setup for the RAG Bot.

Usage:
    from rag_bot.logger import get_logger
    logger = get_logger(__name__)
    logger.info("Processing document...")
"""

import logging
import sys

_configured = False


def setup_logging(level: str = "INFO") -> None:
    """Configure logging for the entire application. Called once at startup."""
    global _configured
    if _configured:
        return

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s │ %(levelname)-7s │ %(name)s │ %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Get a logger for a module. Auto-configures on first call."""
    setup_logging()
    return logging.getLogger(name)
