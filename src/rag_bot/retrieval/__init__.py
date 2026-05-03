"""Retrieval module — Element 4 of the RAG pipeline."""

from rag_bot.retrieval.engine import RetrievalEngine
from rag_bot.retrieval.types import RetrievalResult, RetrievedChunk, QueryVariants

__all__ = ["RetrievalEngine", "RetrievalResult", "RetrievedChunk", "QueryVariants"]