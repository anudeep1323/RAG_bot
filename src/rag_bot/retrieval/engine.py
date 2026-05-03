"""
RetrievalEngine — Element 4 of the RAG pipeline.

Orchestrates all three retrieval stages for every query:

    Stage 0: Query processing
        → classify query type (code/table/broad/prose)
        → generate 3 rephrasings (multi-query, for BM25)
        → generate HyDE document (for vector search)

    Stage 1: Hybrid search
        → vector search with HyDE embedding → target Chroma collection
        → BM25 across all query variants
        → RRF fusion → top-20 candidates

    Stage 2: Cohere reranking
        → cross-encoder rerank → top-5
        → drop chunks below min relevance threshold
        → store Cohere score in metadata

    Stage 3: Parent expansion
        → walk NodeRelationship.PARENT for each hit
        → deduplicate by parent ID
        → summary fallback for broad queries

Output: RetrievalResult ready for Element 5 (generation)
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional

from llama_index.core.schema import TextNode
from llama_index.core.storage.docstore import SimpleDocumentStore
from openai import OpenAI

from rag_bot.config import get_config, RetrievalConfig
from rag_bot.logger import get_logger
from rag_bot.retrieval.expander import ParentExpander
from rag_bot.retrieval.hybrid import HybridSearcher
from rag_bot.retrieval.query import QueryProcessor
from rag_bot.retrieval.reranker import CohereReranker
from rag_bot.retrieval.types import RetrievalResult, RetrievalStats

logger = get_logger(__name__)


class RetrievalEngine:
    """
    Orchestrates the full retrieval pipeline.

    Usage:
        engine = RetrievalEngine(
            embedding_result=embedding_result,
            child_nodes=child_nodes,
        )
        result = engine.retrieve("How does authentication work?")
    """

    def __init__(
        self,
        chroma_collections: Dict[str, object],
        document_store: SimpleDocumentStore,
        child_nodes: List[TextNode],
        config: Optional[RetrievalConfig] = None,
        openai_client: Optional[OpenAI] = None,
    ) -> None:
        self.config = config or get_config().retrieval
        self.client = openai_client or OpenAI(api_key=get_config().openai_api_key)

        self.query_processor = QueryProcessor(self.config, self.client)
        self.hybrid_searcher = HybridSearcher(
            config=self.config,
            client=self.client,
            chroma_collections=chroma_collections,
            all_child_nodes=child_nodes,
        )
        self.reranker = CohereReranker(self.config)
        self.expander = ParentExpander(document_store)

        # Build node_id → TextNode map for fast lookup
        self._node_map: Dict[str, TextNode] = {n.node_id: n for n in child_nodes}

    def retrieve(self, query: str) -> RetrievalResult:
        """
        Full retrieval pipeline for a single query.

        Args:
            query: raw user query string

        Returns:
            RetrievalResult with ranked chunks, query variants, and stats
        """
        start = time.time()
        stats = RetrievalStats()

        # ── Stage 0: Query processing ─────────────────────────────────────────
        query_type = self.query_processor.classify(query)
        stats.query_classification = query_type

        query_variants = self.query_processor.process(query)
        stats.num_query_variants = len(query_variants.all_text_queries) + 1  # +1 for HyDE
        stats.cache_hit = query_variants.cached

        target_collection = self.query_processor.get_target_collection(query_type)
        logger.info(
            f"Query classified as '{query_type}' → collection '{target_collection}'"
        )

        # ── Stage 1: Hybrid search ────────────────────────────────────────────
        fused_results = self.hybrid_searcher.search(
            query_variants=query_variants,
            target_collection=target_collection,
        )
        stats.rrf_merged = len(fused_results)

        # Build metadata maps from fused results for downstream stages
        vector_ranks = {r[0]: r[2] for r in fused_results}
        bm25_ranks = {r[0]: r[3] for r in fused_results}
        rrf_scores = {r[0]: r[1] for r in fused_results}

        # Track which query variant found each node (simplified: all are "hybrid")
        query_variant_map = {r[0]: "hybrid" for r in fused_results}

        # Build (node_id, text) pairs for reranker
        candidates = []
        collection_names: Dict[str, str] = {}
        for node_id, _, _, _ in fused_results:
            node = self._node_map.get(node_id)
            if node:
                candidates.append((node_id, node.get_content()))
                collection_names[node_id] = node.metadata.get("content_type", "prose")

        stats.vector_candidates = sum(1 for r in fused_results if r[2] is not None)
        stats.bm25_candidates = sum(1 for r in fused_results if r[3] is not None)

        # ── Stage 2: Cohere reranking ─────────────────────────────────────────
        reranked = self.reranker.rerank(
            query=query,
            candidates=candidates,
            top_n=self.config.rerank_top_k,
        )
        stats.after_rerank = len(reranked)
        stats.dropped_low_score = len(candidates) - len(reranked)

        # ── Stage 3: Parent expansion ─────────────────────────────────────────
        chunks = self.expander.expand(
            reranked_hits=reranked,
            child_node_map=self._node_map,
            vector_ranks=vector_ranks,
            bm25_ranks=bm25_ranks,
            rrf_scores=rrf_scores,
            collection_names=collection_names,
            query_variants_map=query_variant_map,
        )
        stats.after_dedup = len(chunks)

        stats.duration_seconds = round(time.time() - start, 2)
        logger.info(
            f"Retrieval complete in {stats.duration_seconds}s | "
            f"classification={stats.query_classification} | "
            f"rrf={stats.rrf_merged} | reranked={stats.after_rerank} | "
            f"final={stats.after_dedup}"
        )

        return RetrievalResult(
            chunks=chunks,
            query_variants=query_variants,
            stats=stats,
        )