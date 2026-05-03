"""
Hybrid search — vector search + BM25 + Reciprocal Rank Fusion.

Stage 1 of the retrieval pipeline.

Design:
- Vector search uses the HyDE embedding (hypothetical answer embedding) against
  the target Chroma collection determined by query classification.
- BM25 runs across all text query variants (original + 3 rephrasings) for
  maximum keyword recall.
- RRF merges both ranked lists: score = Σ 1/(k + rank), k=60 (standard).
- Results carry both their vector_rank and bm25_rank for transparency.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from typing import Dict, List, Optional, Tuple
from rag_bot.config import get_config

from llama_index.core.schema import TextNode
from openai import OpenAI
from rank_bm25 import BM25Okapi

from rag_bot.config import RetrievalConfig
from rag_bot.logger import get_logger
from rag_bot.retrieval.types import QueryVariants

logger = get_logger(__name__)

RRF_K = 60          # standard RRF constant
VECTOR_TOP_K = 20   # candidates from vector search
BM25_TOP_K = 20     # candidates from BM25


class HybridSearcher:
    """
    Runs vector + BM25 search and fuses results via RRF.

    Usage:
        searcher = HybridSearcher(config, openai_client, chroma_collections, all_nodes)
        results = searcher.search(query_variants, target_collection="prose")
        # returns list of (node_id, rrf_score, vector_rank, bm25_rank)
    """

    def __init__(
        self,
        config: RetrievalConfig,
        client: OpenAI,
        chroma_collections: Dict[str, object],
        all_child_nodes: List[TextNode],
    ) -> None:
        self.config = config
        self.client = client
        self.collections = chroma_collections
        self.all_nodes = all_child_nodes
        self._node_map: Dict[str, TextNode] = {n.node_id: n for n in all_child_nodes}
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_node_ids: List[str] = []
        self._build_bm25_index()

    def search(
        self,
        query_variants: QueryVariants,
        target_collection: str = "prose",
    ) -> List[Tuple[str, float, Optional[int], Optional[int]]]:
        """
        Run hybrid search and return RRF-fused results.

        Returns list of tuples:
            (node_id, rrf_score, vector_rank, bm25_rank)
        Sorted by rrf_score descending.
        """
        # Vector search using HyDE embedding
        vector_results = self._vector_search(
            text=query_variants.hyde_embedding_text,
            collection_name=target_collection,
            top_k=VECTOR_TOP_K,
        )

        # BM25 search across all text query variants
        bm25_results = self._bm25_search(
            queries=query_variants.all_text_queries,
            top_k=BM25_TOP_K,
        )

        # RRF fusion
        fused = self._rrf_merge(vector_results, bm25_results)
        logger.info(
            f"Hybrid search: {len(vector_results)} vector + "
            f"{len(bm25_results)} BM25 → {len(fused)} fused"
        )
        return fused

    # ── Vector search ─────────────────────────────────────────────────────────

    def _vector_search(
        self,
        text: str,
        collection_name: str,
        top_k: int,
    ) -> List[Tuple[str, int]]:
        """
        Embed text using text-embedding-3-large and query Chroma.
        Returns list of (node_id, rank) sorted by similarity.
        """
        collection = self.collections.get(collection_name)
        if not collection:
            logger.warning(f"Collection '{collection_name}' not found, falling back to prose")
            collection = self.collections.get("prose")
        if not collection:
            return []

        embedding = self._embed(text)
        results = collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, collection.count() or top_k),
            include=["documents", "metadatas", "distances"],
        )

        ids = results.get("ids", [[]])[0]
        return [(node_id, rank) for rank, node_id in enumerate(ids)]

    def _embed(self, text: str) -> List[float]:
        """Embed a single text string using text-embedding-3-large."""
        response = self.client.embeddings.create(
            input=[text],
            model=get_config().embedding.model,
        )
        return response.data[0].embedding

    # ── BM25 search ───────────────────────────────────────────────────────────

    def _build_bm25_index(self) -> None:
        """
        Build BM25 index from all child nodes in memory.
        Called once on init. Index is rebuilt if nodes change.
        Simple whitespace tokenization — good enough for technical docs.
        """
        if not self.all_nodes:
            logger.warning("No nodes available to build BM25 index")
            return

        tokenized = []
        self._bm25_node_ids = []
        for node in self.all_nodes:
            content = node.get_content()
            tokens = content.lower().split()
            tokenized.append(tokens)
            self._bm25_node_ids.append(node.node_id)

        self._bm25 = BM25Okapi(tokenized)
        logger.info(f"BM25 index built: {len(self._bm25_node_ids)} nodes")

    def _bm25_search(
        self,
        queries: List[str],
        top_k: int,
    ) -> List[Tuple[str, int]]:
        """
        Run BM25 search across all query variants and merge by best rank.
        Returns list of (node_id, best_rank) across all query variants.
        """
        if not self._bm25:
            return []

        # Track best rank per node across all query variants
        best_ranks: Dict[str, int] = {}
        for query in queries:
            tokens = query.lower().split()
            scores = self._bm25.get_scores(tokens)

            # Get top-k indices sorted by score descending
            ranked_indices = sorted(
                range(len(scores)), key=lambda i: scores[i], reverse=True
            )[:top_k]

            for rank, idx in enumerate(ranked_indices):
                node_id = self._bm25_node_ids[idx]
                if node_id not in best_ranks or rank < best_ranks[node_id]:
                    best_ranks[node_id] = rank

        # Sort by best rank and return top_k
        sorted_results = sorted(best_ranks.items(), key=lambda x: x[1])[:top_k]
        return sorted_results  # list of (node_id, rank)

    # ── RRF fusion ────────────────────────────────────────────────────────────

    def _rrf_merge(
        self,
        vector_results: List[Tuple[str, int]],
        bm25_results: List[Tuple[str, int]],
    ) -> List[Tuple[str, float, Optional[int], Optional[int]]]:
        """
        Reciprocal Rank Fusion: score = Σ 1/(k + rank) across both lists.

        Returns list of (node_id, rrf_score, vector_rank, bm25_rank)
        sorted by rrf_score descending.
        """
        rrf_scores: Dict[str, float] = defaultdict(float)
        vector_ranks: Dict[str, int] = {}
        bm25_ranks: Dict[str, int] = {}

        for node_id, rank in vector_results:
            rrf_scores[node_id] += 1.0 / (RRF_K + rank)
            vector_ranks[node_id] = rank

        for node_id, rank in bm25_results:
            rrf_scores[node_id] += 1.0 / (RRF_K + rank)
            bm25_ranks[node_id] = rank

        merged = [
            (
                node_id,
                score,
                vector_ranks.get(node_id),
                bm25_ranks.get(node_id),
            )
            for node_id, score in rrf_scores.items()
        ]
        merged.sort(key=lambda x: x[1], reverse=True)
        return merged

    def get_node(self, node_id: str) -> Optional[TextNode]:
        """Retrieve a TextNode by ID from the in-memory node map."""
        return self._node_map.get(node_id)