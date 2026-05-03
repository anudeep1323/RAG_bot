"""
Query processing — classification, multi-query rephrasing, and HyDE.

Three responsibilities:
1. Query classification — detects query type (code/table/prose/broad) to route
   vector search to the correct Chroma collection.
2. Multi-query — generates 3 rephrasings (literal, conceptual, keyword-focused)
   used for BM25 search to improve recall.
3. HyDE (Hypothetical Document Embeddings) — generates a hypothetical answer
   document, embeds it, and uses that embedding for vector search instead of
   the raw query. Outperforms standard query embedding on most benchmarks.

All three are cached by query hash to avoid redundant API calls.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Dict, Optional, Tuple

from openai import OpenAI

from rag_bot.config import RetrievalConfig
from rag_bot.logger import get_logger
from rag_bot.retrieval.types import QueryVariants

logger = get_logger(__name__)

# Chroma collection names that map to query types
QUERY_TYPE_COLLECTION_MAP = {
    "code": "code",
    "table": "tables",
    "broad": "summaries",
    "prose": "prose",
}

CLASSIFICATION_PROMPT = """Classify the user query into exactly one of these types:
- code: asks about code, functions, implementation, programming
- table: asks about structured data, numbers, statistics, comparisons
- broad: asks a high-level question about a whole document or large section
- prose: everything else — factual questions, explanations, definitions

Respond with ONLY the type word, nothing else."""

REPHRASING_PROMPT = """Generate exactly 3 rephrasings of the following query.
Each rephrasing should take a different approach:
1. Literal — same meaning, different words
2. Conceptual — focus on the underlying concept being asked about
3. Keyword — stripped down to key search terms only

Respond with JSON: {"rephrasings": ["...", "...", "..."]}
No other text."""

HYDE_PROMPT = """Write a short, dense paragraph (100-150 words) that would be
a good answer to the following question. Write it as if it were extracted from
a technical document. Be specific and factual. Do not mention that this is hypothetical.

Question: {query}"""


class QueryProcessor:
    """
    Handles all query transformation before retrieval.

    Usage:
        processor = QueryProcessor(config, openai_client)
        variants = processor.process("How does authentication work?")
        # variants.hyde_document → embed for vector search
        # variants.all_text_queries → use for BM25
        # processor.classify(query) → which collection to search
    """

    def __init__(self, config: RetrievalConfig, client: OpenAI) -> None:
        self.config = config
        self.client = client
        self._cache: Dict[str, QueryVariants] = {}

    def process(self, query: str) -> QueryVariants:
        """
        Full query processing pipeline:
        1. Check cache
        2. Generate 3 rephrasings
        3. Generate HyDE document
        Returns QueryVariants with all forms.
        """
        cache_key = self._hash(query)
        if cache_key in self._cache:
            logger.debug(f"Cache hit for query: {query[:60]}")
            cached = self._cache[cache_key]
            cached.cached = True
            return cached

        rephrasings = self._generate_rephrasings(query)
        hyde_doc = self._generate_hyde(query)

        variants = QueryVariants(
            original=query,
            rephrasings=rephrasings,
            hyde_document=hyde_doc,
            cached=False,
        )
        self._cache[cache_key] = variants
        return variants

    def classify(self, query: str) -> str:
        """
        Classify query type for collection routing.
        Returns one of: code, table, broad, prose.
        Falls back to 'prose' on any failure.
        """
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",   # fast + cheap for classification
                messages=[
                    {"role": "system", "content": CLASSIFICATION_PROMPT},
                    {"role": "user", "content": query},
                ],
                temperature=0.0,
                max_tokens=10,
            )
            result = response.choices[0].message.content.strip().lower()
            if result in QUERY_TYPE_COLLECTION_MAP:
                logger.debug(f"Query classified as: {result}")
                return result
            return "prose"
        except Exception as e:
            logger.warning(f"Query classification failed: {e}, defaulting to prose")
            return "prose"

    def get_target_collection(self, query_type: str) -> str:
        """Map query type to Chroma collection name."""
        return QUERY_TYPE_COLLECTION_MAP.get(query_type, "prose")

    # ── Private helpers ───────────────────────────────────────────────────────

    def _generate_rephrasings(self, query: str) -> list[str]:
        """Generate 3 rephrasings via GPT-4o. Falls back to empty list on failure."""
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": REPHRASING_PROMPT},
                    {"role": "user", "content": query},
                ],
                temperature=0.7,
                max_tokens=300,
            )
            raw = response.choices[0].message.content.strip()
            data = json.loads(raw)
            rephrasings = data.get("rephrasings", [])[:3]
            logger.debug(f"Generated {len(rephrasings)} rephrasings")
            return rephrasings
        except Exception as e:
            logger.warning(f"Rephrasing failed: {e}")
            return []

    def _generate_hyde(self, query: str) -> str:
        """
        Generate a hypothetical answer document via GPT-4o.
        This document gets embedded and used for vector search instead of
        the raw query — dramatically improves semantic similarity matching.
        Falls back to the original query on failure.
        """
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "user", "content": HYDE_PROMPT.format(query=query)},
                ],
                temperature=0.5,
                max_tokens=250,
            )
            hyde = response.choices[0].message.content.strip()
            logger.debug(f"HyDE document generated: {len(hyde)} chars")
            return hyde
        except Exception as e:
            logger.warning(f"HyDE generation failed: {e}, falling back to original query")
            return query

    def _hash(self, query: str) -> str:
        return hashlib.md5(query.strip().lower().encode()).hexdigest()