"""
Element 2: Adaptive Chunking Engine.

Routes each ExtractedElement to the right chunking strategy based on
its ContentType, then enriches every chunk with contextual metadata
and parent-child relationships for small-to-big retrieval.

Public API:
    from rag_bot.chunking import ChunkingEngine
    engine = ChunkingEngine()
    nodes = engine.chunk(elements)
"""

from rag_bot.chunking.engine import ChunkingEngine

__all__ = ["ChunkingEngine"]