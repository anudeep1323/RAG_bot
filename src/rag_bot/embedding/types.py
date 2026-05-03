"""Types for the embedding module."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from llama_index.core.schema import TextNode


@dataclass
class CollectionStats:
    """Stats for a single Chroma collection."""

    collection_name: str
    nodes_upserted: int
    nodes_skipped: int  # low_confidence excluded from embedding
    tokens_used: int
    cost_usd: float


@dataclass
class EmbeddingStats:
    """Aggregate stats across all embedding operations."""

    total_nodes_embedded: int = 0
    total_nodes_skipped: int = 0
    total_tokens_used: int = 0
    total_cost_usd: float = 0.0
    summaries_generated: int = 0
    summary_tokens_used: int = 0
    summary_cost_usd: float = 0.0
    collection_stats: Dict[str, CollectionStats] = field(default_factory=dict)
    duration_seconds: float = 0.0

    @property
    def grand_total_cost_usd(self) -> float:
        return self.total_cost_usd + self.summary_cost_usd


@dataclass
class EmbeddingResult:
    """
    Output of EmbeddingEngine.

    - chroma_collections: dict of collection_name → Chroma collection handle
    - document_store: LlamaIndex SimpleDocumentStore holding parent nodes (not embedded)
    - summary_nodes: list of TextNodes representing document-level summaries (embedded in
      'summaries' Chroma collection)
    - stats: token usage, costs, timing
    """

    chroma_collections: Dict[str, object]  # collection_name → chromadb.Collection
    document_store: object  # llama_index SimpleDocumentStore
    summary_nodes: List[TextNode]
    stats: EmbeddingStats
    persist_dir: Optional[str] = None