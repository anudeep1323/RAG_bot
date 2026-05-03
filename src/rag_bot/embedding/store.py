"""
Chroma vector store management.

Design decisions:
- One Chroma collection per ContentType (code, table, prose, etc.)
  so queries can be routed to the right collection at retrieval time.
- A separate 'summaries' collection for document-level summary nodes.
- Parent nodes go into LlamaIndex SimpleDocumentStore (not embedded).
- Nodes with exclude_from_embedding=True in metadata are skipped.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import chromadb
from chromadb.config import Settings
from llama_index.core.schema import TextNode

from rag_bot.config import EmbeddingConfig
from rag_bot.logger import get_logger
from rag_bot.types import ContentType

logger = get_logger(__name__)

# Maps ContentType enum values to Chroma collection names.
# ContentTypes that share embedding characteristics are grouped together.
COLLECTION_MAP: Dict[str, str] = {
    ContentType.TEXT.value: "prose",
    ContentType.STRUCTURED_TEXT.value: "prose",
    ContentType.SCANNED_TEXT.value: "prose",
    ContentType.TABLE.value: "tables",
    ContentType.CODE.value: "code",
    ContentType.IMAGE_DESCRIPTION.value: "images",
    ContentType.SLIDE.value: "slides",
}

SUMMARY_COLLECTION = "summaries"

# Cost per 1M tokens for text-embedding-3-large (as of 2025-01)
EMBEDDING_COST_PER_1M_TOKENS = 0.13


def get_collection_name(content_type: str) -> str:
    """Resolve a ContentType value to its Chroma collection name."""
    return COLLECTION_MAP.get(content_type, "prose")


def build_chroma_client(persist_dir: str) -> chromadb.ClientAPI:
    """
    Create a persistent Chroma client.
    Uses DuckDB+Parquet backend via PersistentClient.
    """
    return chromadb.PersistentClient(
        path=persist_dir,
        settings=Settings(anonymized_telemetry=False),
    )


def get_or_create_collections(
    client: chromadb.ClientAPI,
    collection_names: Optional[List[str]] = None,
) -> Dict[str, chromadb.Collection]:
    """
    Get or create all required Chroma collections.
    Returns dict of collection_name → Collection.
    """
    names = collection_names or list(set(COLLECTION_MAP.values())) + [SUMMARY_COLLECTION]
    collections: Dict[str, chromadb.Collection] = {}
    for name in names:
        collections[name] = client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},  # cosine similarity for OpenAI embeddings
        )
        logger.debug(f"Collection ready: {name}")
    return collections


def filter_embeddable_nodes(nodes: List[TextNode]) -> Tuple[List[TextNode], int]:
    """
    Split nodes into embeddable and skipped.
    Nodes with metadata.exclude_from_embedding=True are excluded.
    Returns (embeddable_nodes, skipped_count).
    """
    embeddable, skipped = [], 0
    for node in nodes:
        if node.metadata.get("exclude_from_embedding", False):
            skipped += 1
            logger.debug(
                f"Skipping node {node.node_id}: "
                f"exclude_from_embedding=True "
                f"(reason: {node.metadata.get('low_confidence_reason', 'unknown')})"
            )
        else:
            embeddable.append(node)
    return embeddable, skipped


def upsert_nodes_to_collection(
    collection: chromadb.Collection,
    nodes: List[TextNode],
    embeddings: List[List[float]],
) -> int:
    """
    Upsert TextNodes + their embeddings into a Chroma collection.
    Metadata is stored alongside for filtering at retrieval time.
    Returns count of upserted nodes.
    """
    if not nodes:
        return 0

    ids = [node.node_id for node in nodes]
    documents = [node.get_content() for node in nodes]
    metadatas = [_sanitize_metadata(node.metadata) for node in nodes]

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    return len(nodes)


def _sanitize_metadata(metadata: dict) -> dict:
    """
    Chroma only accepts str/int/float/bool metadata values.
    Convert lists, None, and other types to strings.
    """
    sanitized = {}
    for k, v in metadata.items():
        if isinstance(v, (str, int, float, bool)):
            sanitized[k] = v
        elif v is None:
            sanitized[k] = ""
        else:
            sanitized[k] = str(v)
    return sanitized


def estimate_embedding_cost(total_tokens: int) -> float:
    """Estimate USD cost for embedding a given number of tokens."""
    return (total_tokens / 1_000_000) * EMBEDDING_COST_PER_1M_TOKENS