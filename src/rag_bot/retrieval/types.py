"""Types for the retrieval module."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from llama_index.core.schema import TextNode


@dataclass
class RetrievedChunk:
    """
    A single retrieved chunk with full context and scoring metadata.
    Carries both the child node (for reference) and its expanded parent context.
    """
    child_node: TextNode
    parent_node: Optional[TextNode]         # None if no parent found
    cohere_score: float                     # Cohere relevance score 0-1
    vector_rank: Optional[int]              # rank in vector search results
    bm25_rank: Optional[int]               # rank in BM25 results
    rrf_score: float                        # fused RRF score
    query_variant: str                      # which query variant retrieved this
    collection_name: str                    # which Chroma collection it came from
    is_summary: bool = False               # True if from summaries collection

    @property
    def context_text(self) -> str:
        """Return parent text if available, else child text."""
        if self.parent_node:
            return self.parent_node.get_content()
        return self.child_node.get_content()

    @property
    def confidence(self) -> str:
        """Human-readable confidence label based on Cohere score."""
        if self.cohere_score >= 0.7:
            return "high"
        elif self.cohere_score >= 0.4:
            return "medium"
        return "low"


@dataclass
class QueryVariants:
    """All query forms generated for a single user query."""
    original: str
    rephrasings: List[str]          # 3 multi-query rephrasings
    hyde_document: str              # hypothetical answer document
    cached: bool = False            # True if loaded from cache

    @property
    def all_text_queries(self) -> List[str]:
        """All text queries for BM25 (original + rephrasings)."""
        return [self.original] + self.rephrasings

    @property
    def hyde_embedding_text(self) -> str:
        """Text to embed for HyDE vector search."""
        return self.hyde_document


@dataclass
class RetrievalStats:
    """Observability stats for a single retrieval run."""
    query_classification: str = ""         # detected query type
    num_query_variants: int = 0
    vector_candidates: int = 0
    bm25_candidates: int = 0
    rrf_merged: int = 0
    after_rerank: int = 0
    after_dedup: int = 0
    dropped_low_score: int = 0
    summary_fallbacks: int = 0
    cache_hit: bool = False
    duration_seconds: float = 0.0
    cohere_tokens_used: int = 0


@dataclass
class RetrievalResult:
    """
    Output of RetrievalEngine. Passed directly to Element 5 (generation).

    chunks: final ranked list of RetrievedChunk, ready for LLM context
    query_variants: all query forms used during retrieval
    stats: full observability breakdown
    """
    chunks: List[RetrievedChunk]
    query_variants: QueryVariants
    stats: RetrievalStats

    @property
    def contexts(self) -> List[str]:
        """Convenience: list of context texts in rank order."""
        return [c.context_text for c in self.chunks]

    @property
    def has_high_confidence(self) -> bool:
        """True if at least one chunk has high Cohere confidence."""
        return any(c.confidence == "high" for c in self.chunks)