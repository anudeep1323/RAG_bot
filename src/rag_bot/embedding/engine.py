"""
EmbeddingEngine — Element 3 of the RAG pipeline.

Three-tier architecture:
    Tier 1 (child nodes)       → text-embedding-3-large → Chroma (per-ContentType collection)
    Tier 2 (parent nodes)      → LlamaIndex SimpleDocumentStore (no embedding)
    Tier 3 (document summaries)→ GPT-4o summary → text-embedding-3-large → Chroma 'summaries'

Key design decisions:
    - Child nodes are embedded; parent nodes are NOT (long chunks = weak embeddings).
    - Per-ContentType Chroma collections keep code/table/prose vector spaces separate,
      improving retrieval precision when query type is known.
    - Document summaries handle broad queries no child chunk answers alone.
    - Nodes with metadata.exclude_from_embedding=True are stored in docstore but
      skipped during embedding (produced by Element 2 quality gate).
    - Embeddings are batched to respect OpenAI rate limits.
    - All costs/token usage tracked in EmbeddingStats.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional

from llama_index.core import StorageContext
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.schema import TextNode
from openai import OpenAI

from rag_bot.chunking.engine import ChunkingResult
from rag_bot.config import get_config, EmbeddingConfig
from rag_bot.logger import get_logger
from rag_bot.embedding.store import (
    build_chroma_client,
    estimate_embedding_cost,
    filter_embeddable_nodes,
    get_collection_name,
    get_or_create_collections,
    upsert_nodes_to_collection,
    SUMMARY_COLLECTION,
)
from rag_bot.embedding.summarizer import DocumentSummarizer
from rag_bot.embedding.types import CollectionStats, EmbeddingResult, EmbeddingStats

logger = get_logger(__name__)

# OpenAI embedding cost per 1M tokens (text-embedding-3-large, 2025-01)
EMBED_COST_PER_1M = 0.13
# GPT-4o cost per 1M tokens (blended input+output approx)
GPT4O_COST_PER_1M = 5.00
# Max nodes per embedding API call (OpenAI limit: 2048 inputs per request)
EMBEDDING_BATCH_SIZE = 512


class EmbeddingEngine:
    """
    Orchestrates three-tier embedding and storage.

    Usage:
        engine = EmbeddingEngine(persist_dir="data/chroma")
        result = engine.embed(chunking_result)
    """

    def __init__(
        self,
        persist_dir: str = "data/chroma",
        config: Optional[EmbeddingConfig] = None,
        openai_client: Optional[OpenAI] = None,
    ) -> None:
        self.persist_dir = persist_dir
        self.config = config or get_config().embedding
        self.client = openai_client or OpenAI(api_key=get_config().openai_api_key)
        self.chroma_client = build_chroma_client(persist_dir)
        self.summarizer = DocumentSummarizer(config=self.config, client=self.client)

    def embed(self, chunking_result: ChunkingResult) -> EmbeddingResult:
        """
        Main entry point. Processes a ChunkingResult through all three tiers.

        Args:
            chunking_result: Output of ChunkingEngine containing child + parent nodes.

        Returns:
            EmbeddingResult with all collections, docstore, summaries, and stats.
        """
        start = time.time()
        stats = EmbeddingStats()

        # ── Tier 2: Parent nodes → SimpleDocumentStore (no embedding) ──────────
        logger.info(f"Storing {len(chunking_result.parent_nodes)} parent nodes in docstore")
        document_store = self._build_document_store(chunking_result.parent_nodes)

        # ── Tier 1: Child nodes → Chroma (per ContentType collection) ───────────
        logger.info(f"Embedding {len(chunking_result.child_nodes)} child nodes")
        collections = get_or_create_collections(self.chroma_client)
        child_stats = self._embed_child_nodes(
            nodes=chunking_result.child_nodes,
            collections=collections,
        )
        stats.total_nodes_embedded = child_stats["embedded"]
        stats.total_nodes_skipped = child_stats["skipped"]
        stats.total_tokens_used = child_stats["tokens"]
        stats.total_cost_usd = child_stats["cost"]
        stats.collection_stats = child_stats["per_collection"]

        # ── Tier 3: Document summaries → GPT-4o → Chroma 'summaries' ────────────
        logger.info("Generating document-level summaries")
        summary_nodes, summary_tokens = self.summarizer.generate_summaries(
            chunking_result.parent_nodes
        )
        stats.summaries_generated = len(summary_nodes)
        stats.summary_tokens_used = summary_tokens
        stats.summary_cost_usd = (summary_tokens / 1_000_000) * GPT4O_COST_PER_1M

        if summary_nodes:
            self._embed_summary_nodes(summary_nodes, collections[SUMMARY_COLLECTION])

        stats.duration_seconds = round(time.time() - start, 2)
        logger.info(
            f"Embedding complete in {stats.duration_seconds}s | "
            f"embedded={stats.total_nodes_embedded} | "
            f"skipped={stats.total_nodes_skipped} | "
            f"summaries={stats.summaries_generated} | "
            f"total_cost=${stats.grand_total_cost_usd:.4f}"
        )

        return EmbeddingResult(
            chroma_collections=collections,
            document_store=document_store,
            summary_nodes=summary_nodes,
            stats=stats,
            persist_dir=self.persist_dir,
        )

    # ────────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ────────────────────────────────────────────────────────────────────────────

    def _build_document_store(self, parent_nodes: List[TextNode]) -> SimpleDocumentStore:
        """
        Store parent nodes in LlamaIndex SimpleDocumentStore.
        Parent nodes are NOT embedded — they exist solely for context expansion
        at retrieval time via NodeRelationship traversal.
        """
        docstore = SimpleDocumentStore()
        docstore.add_documents(parent_nodes)
        return docstore

    def _embed_child_nodes(
        self,
        nodes: List[TextNode],
        collections: Dict[str, object],
    ) -> dict:
        """
        Embed child nodes and upsert into per-ContentType Chroma collections.

        Flow:
            1. Filter out nodes with exclude_from_embedding=True
            2. Group remaining nodes by ContentType → collection name
            3. Batch embed each group
            4. Upsert embeddings + metadata into correct collection
        """
        embeddable, skipped = filter_embeddable_nodes(nodes)
        total_tokens = 0
        total_embedded = 0
        per_collection: Dict[str, CollectionStats] = {}

        # Group by target collection
        groups: Dict[str, List[TextNode]] = {}
        for node in embeddable:
            col_name = get_collection_name(node.metadata.get("content_type", ""))
            groups.setdefault(col_name, []).append(node)

        for col_name, col_nodes in groups.items():
            logger.info(f"Embedding {len(col_nodes)} nodes → collection '{col_name}'")
            embeddings, tokens = self._batch_embed(
                texts=[n.get_content() for n in col_nodes]
            )
            total_tokens += tokens

            upserted = upsert_nodes_to_collection(
                collection=collections[col_name],
                nodes=col_nodes,
                embeddings=embeddings,
            )
            total_embedded += upserted

            cost = estimate_embedding_cost(tokens)
            per_collection[col_name] = CollectionStats(
                collection_name=col_name,
                nodes_upserted=upserted,
                nodes_skipped=0,  # skipped counted globally
                tokens_used=tokens,
                cost_usd=cost,
            )

        return {
            "embedded": total_embedded,
            "skipped": skipped,
            "tokens": total_tokens,
            "cost": estimate_embedding_cost(total_tokens),
            "per_collection": per_collection,
        }

    def _embed_summary_nodes(
        self,
        summary_nodes: List[TextNode],
        summary_collection: object,
    ) -> None:
        """Embed summary nodes and upsert into the 'summaries' collection."""
        texts = [n.get_content() for n in summary_nodes]
        embeddings, tokens = self._batch_embed(texts)
        upsert_nodes_to_collection(
            collection=summary_collection,
            nodes=summary_nodes,
            embeddings=embeddings,
        )
        logger.info(f"Upserted {len(summary_nodes)} summary nodes ({tokens} tokens)")

    def _batch_embed(self, texts: List[str]) -> tuple[List[List[float]], int]:
        """
        Embed a list of texts using text-embedding-3-large in batches.
        Respects OpenAI's per-request input limit.

        Returns:
            embeddings: list of embedding vectors (same order as input texts)
            total_tokens: total tokens consumed
        """
        all_embeddings: List[List[float]] = []
        total_tokens = 0

        for i in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            batch = texts[i : i + EMBEDDING_BATCH_SIZE]
            response = self.client.embeddings.create(
                input=batch,
                model=self.config.model,  # text-embedding-3-large
            )
            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)
            total_tokens += response.usage.total_tokens

        return all_embeddings, total_tokens