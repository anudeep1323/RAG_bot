"""
Parent node expansion — Stage 3 of the retrieval pipeline.

Takes reranked child node hits and expands each to its parent node, giving
the LLM rich 2048-token context windows instead of 256-token child chunks.

Two key additions over naive expansion:
1. Deduplication — if two child hits share the same parent, the parent is
   only included once (avoids duplicate context in the LLM prompt).
2. Summary fallback — if the hit is from the summaries collection, there is
   no parent node. Instead, we use the summary's parent_node_ids metadata
   to fetch all linked parent nodes directly from the docstore.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Set, Tuple

from llama_index.core.schema import NodeRelationship, TextNode
from llama_index.core.storage.docstore import SimpleDocumentStore

from rag_bot.logger import get_logger
from rag_bot.retrieval.types import RetrievedChunk

logger = get_logger(__name__)


class ParentExpander:
    """
    Expands child node hits to their parent nodes.

    Usage:
        expander = ParentExpander(document_store)
        chunks = expander.expand(reranked_hits, child_node_map, collection_name_map)
    """

    def __init__(self, document_store: SimpleDocumentStore) -> None:
        self.docstore = document_store

    def expand(
        self,
        reranked_hits: List[Tuple[str, float]],             # (node_id, cohere_score)
        child_node_map: Dict[str, TextNode],                 # node_id → TextNode
        vector_ranks: Dict[str, Optional[int]],
        bm25_ranks: Dict[str, Optional[int]],
        rrf_scores: Dict[str, float],
        collection_names: Dict[str, str],                    # node_id → collection
        query_variants_map: Dict[str, str],                  # node_id → query variant
    ) -> List[RetrievedChunk]:
        """
        Expand each reranked child hit to its parent context.

        Flow per hit:
        1. Look up child TextNode
        2. If from summaries collection → summary fallback path
        3. Else → walk NodeRelationship.PARENT to fetch parent from docstore
        4. Deduplicate by parent node ID
        5. Build RetrievedChunk with all metadata

        Returns list of RetrievedChunk sorted by Cohere score desc.
        """
        seen_parent_ids: Set[str] = set()
        chunks: List[RetrievedChunk] = []

        for node_id, cohere_score in reranked_hits:
            child_node = child_node_map.get(node_id)
            if not child_node:
                logger.warning(f"Child node {node_id} not found in node map, skipping")
                continue

            collection = collection_names.get(node_id, "prose")
            is_summary = collection == "summaries"

            if is_summary:
                # Summary fallback: fetch all linked parent nodes
                summary_chunks = self._expand_summary(
                    summary_node=child_node,
                    cohere_score=cohere_score,
                    seen_parent_ids=seen_parent_ids,
                    vector_rank=vector_ranks.get(node_id),
                    bm25_rank=bm25_ranks.get(node_id),
                    rrf_score=rrf_scores.get(node_id, 0.0),
                    query_variant=query_variants_map.get(node_id, "original"),
                    collection=collection,
                )
                chunks.extend(summary_chunks)
            else:
                # Standard path: walk to parent
                chunk = self._expand_child(
                    child_node=child_node,
                    cohere_score=cohere_score,
                    seen_parent_ids=seen_parent_ids,
                    vector_rank=vector_ranks.get(node_id),
                    bm25_rank=bm25_ranks.get(node_id),
                    rrf_score=rrf_scores.get(node_id, 0.0),
                    query_variant=query_variants_map.get(node_id, "original"),
                    collection=collection,
                )
                if chunk:
                    chunks.append(chunk)

        logger.info(
            f"Parent expansion: {len(reranked_hits)} hits → "
            f"{len(chunks)} chunks after dedup"
        )
        return chunks

    # ── Private helpers ───────────────────────────────────────────────────────

    def _expand_child(
        self,
        child_node: TextNode,
        cohere_score: float,
        seen_parent_ids: Set[str],
        vector_rank: Optional[int],
        bm25_rank: Optional[int],
        rrf_score: float,
        query_variant: str,
        collection: str,
    ) -> Optional[RetrievedChunk]:
        """
        Fetch parent node for a child hit.
        Returns None if parent already seen (deduplication).
        """
        parent_node = self._fetch_parent(child_node)

        if parent_node:
            parent_id = parent_node.node_id
            if parent_id in seen_parent_ids:
                logger.debug(f"Deduplicating parent {parent_id} — already included")
                return None
            seen_parent_ids.add(parent_id)
        else:
            # No parent found — use child node alone
            if child_node.node_id in seen_parent_ids:
                return None
            seen_parent_ids.add(child_node.node_id)

        return RetrievedChunk(
            child_node=child_node,
            parent_node=parent_node,
            cohere_score=cohere_score,
            vector_rank=vector_rank,
            bm25_rank=bm25_rank,
            rrf_score=rrf_score,
            query_variant=query_variant,
            collection_name=collection,
            is_summary=False,
        )

    def _expand_summary(
        self,
        summary_node: TextNode,
        cohere_score: float,
        seen_parent_ids: Set[str],
        vector_rank: Optional[int],
        bm25_rank: Optional[int],
        rrf_score: float,
        query_variant: str,
        collection: str,
    ) -> List[RetrievedChunk]:
        """
        Summary fallback: a summary node has no single parent.
        Instead, fetch all linked parent nodes via parent_node_ids metadata.
        Returns one RetrievedChunk per unique parent not yet seen.
        """
        raw_ids = summary_node.metadata.get("parent_node_ids", "")
        try:
            parent_ids = eval(raw_ids) if raw_ids else []
        except Exception:
            parent_ids = []

        if not parent_ids:
            # Fallback: return the summary itself as context
            return [RetrievedChunk(
                child_node=summary_node,
                parent_node=None,
                cohere_score=cohere_score,
                vector_rank=vector_rank,
                bm25_rank=bm25_rank,
                rrf_score=rrf_score,
                query_variant=query_variant,
                collection_name=collection,
                is_summary=True,
            )]

        chunks = []
        for parent_id in parent_ids:
            if parent_id in seen_parent_ids:
                continue
            parent_node = self._fetch_by_id(parent_id)
            if not parent_node:
                continue
            seen_parent_ids.add(parent_id)
            chunks.append(RetrievedChunk(
                child_node=summary_node,
                parent_node=parent_node,
                cohere_score=cohere_score,
                vector_rank=vector_rank,
                bm25_rank=bm25_rank,
                rrf_score=rrf_score,
                query_variant=query_variant,
                collection_name=collection,
                is_summary=True,
            ))
        return chunks

    def _fetch_parent(self, child_node: TextNode) -> Optional[TextNode]:
        """Walk NodeRelationship.PARENT to fetch parent from docstore."""
        parent_info = child_node.relationships.get(NodeRelationship.PARENT)
        if not parent_info:
            return None
        return self._fetch_by_id(parent_info.node_id)

    def _fetch_by_id(self, node_id: str) -> Optional[TextNode]:
        """Fetch a node from the SimpleDocumentStore by ID."""
        try:
            node = self.docstore.get_document(node_id)
            return node
        except Exception as e:
            logger.warning(f"Could not fetch node {node_id} from docstore: {e}")
            return None