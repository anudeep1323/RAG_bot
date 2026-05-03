"""Embedding module — Element 3 of the RAG pipeline."""

from rag_bot.embedding.engine import EmbeddingEngine
from rag_bot.embedding.types import EmbeddingResult, EmbeddingStats

__all__ = ["EmbeddingEngine", "EmbeddingResult", "EmbeddingStats"]