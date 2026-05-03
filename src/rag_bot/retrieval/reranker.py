"""
Cohere Rerank wrapper — Stage 2 of the retrieval pipeline.

Takes the RRF-fused candidates (up to 20) and reranks them using Cohere's
cross-encoder model. Cross-encoders jointly encode the query + document, giving
much more accurate relevance scores than bi-encoder similarity alone.

Key additions over naive reranking:
- Cohere relevance score stored in RetrievedChunk metadata for citation confidence
- Min score threshold: chunks below the threshold are dropped entirely
- Falls back gracefully if Cohere API is unavailable (returns original order)
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple
from rag_bot.config import get_config
import cohere

from rag_bot.config import RetrievalConfig
from rag_bot.logger import get_logger

logger = get_logger(__name__)

# Chunks with Cohere relevance score below this are dropped.
# 0.1 is intentionally permissive — the reranker handles precision,
# this just removes truly irrelevant results.
MIN_RELEVANCE_SCORE = 0.1

# Cohere rerank model — rerank-english-v3.0 is the current best
COHERE_RERANK_MODEL = "rerank-english-v3.0"


class CohereReranker:
    """
    Reranks candidates using Cohere Rerank v3.

    Usage:
        reranker = CohereReranker(config)
        reranked = reranker.rerank(query, candidates, top_n=5)
        # returns list of (node_id, cohere_score) sorted by score desc
    """

    def __init__(self, config: RetrievalConfig) -> None:
        self.config = config
        self.client = cohere.Client(api_key=get_config().cohere_api_key)
        self.top_n = get_config().retrieval.rerank_top_k# default 5
        self.min_score = MIN_RELEVANCE_SCORE

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[str, str]],   # list of (node_id, text)
        top_n: Optional[int] = None,
    ) -> List[Tuple[str, float]]:
        """
        Rerank candidates against the query using Cohere cross-encoder.

        Args:
            query: original user query
            candidates: list of (node_id, text) tuples
            top_n: how many to return (defaults to config.rerank_top_k)

        Returns:
            list of (node_id, cohere_score) sorted by score desc,
            filtered to >= min_score threshold
        """
        if not candidates:
            return []

        n = top_n or self.top_n
        documents = [text for _, text in candidates]
        node_ids = [node_id for node_id, _ in candidates]

        try:
            response = self.client.rerank(
                model=COHERE_RERANK_MODEL,
                query=query,
                documents=documents,
                top_n=min(n, len(documents)),
                return_documents=False,
            )

            results = []
            dropped = 0
            for hit in response.results:
                score = hit.relevance_score
                node_id = node_ids[hit.index]

                if score < self.min_score:
                    dropped += 1
                    logger.debug(
                        f"Dropped node {node_id}: score {score:.3f} < threshold {self.min_score}"
                    )
                    continue

                results.append((node_id, score))

            logger.info(
                f"Reranked {len(candidates)} → {len(results)} "
                f"(dropped {dropped} below threshold)"
            )
            return results

        except Exception as e:
            logger.error(f"Cohere rerank failed: {e} — returning original order")
            return self._fallback_ranking(candidates, n)

    def _fallback_ranking(
        self,
        candidates: List[Tuple[str, str]],
        top_n: int,
    ) -> List[Tuple[str, float]]:
        """
        Fallback when Cohere is unavailable.
        Returns top_n candidates with synthetic decreasing scores.
        """
        results = []
        for i, (node_id, _) in enumerate(candidates[:top_n]):
            synthetic_score = max(0.5 - (i * 0.05), 0.1)
            results.append((node_id, synthetic_score))
        return results