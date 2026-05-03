"""
GenerationEngine — Element 5 of the RAG pipeline.

Takes RetrievalResult from Element 4 and produces a final grounded answer.

Flow:
    1. Insufficient context check — if no chunk meets min relevance, return
       canned fallback response without calling GPT-4o (saves cost, avoids hallucination)
    2. Build citation context — number each chunk, label with confidence level
    3. Auto-select synthesis mode — compact / refine / tree_summarize
    4. Synthesize answer — GPT-4o generates answer with [N] inline citations
    5. Extract used citations — parse which [N] markers appear in the answer
    6. Compute answer confidence — average Cohere score of cited chunks
    7. Return GenerationResult
"""

from __future__ import annotations

import logging
from typing import List, Optional

from openai import OpenAI

from rag_bot.config import get_config, GenerationConfig
from rag_bot.generation.citations import (
    build_citation_context,
    compute_answer_confidence,
    estimate_cost,
    extract_used_citations,
)
from rag_bot.generation.synthesizer import SynthesisEngine, select_synthesis_mode
from rag_bot.generation.types import GenerationResult
from rag_bot.logger import get_logger
from rag_bot.retrieval.types import RetrievalResult

logger = get_logger(__name__)

# If the best chunk scores below this, skip GPT-4o and return fallback
SUFFICIENT_CONTEXT_THRESHOLD = 0.15

FALLBACK_ANSWER = (
    "I couldn't find sufficiently relevant information in the document "
    "to answer this question confidently. Please try rephrasing your question "
    "or check if the document contains information about this topic."
)


class GenerationEngine:
    """
    Orchestrates answer generation from retrieved chunks.

    Usage:
        engine = GenerationEngine()
        result = engine.generate(query, retrieval_result)
        print(result.formatted_answer())
    """

    def __init__(
        self,
        config: Optional[GenerationConfig] = None,
        openai_client: Optional[OpenAI] = None,
    ) -> None:
        self.config = config or get_config().generation
        self.client = openai_client or OpenAI(api_key=get_config().openai_api_key)
        self.synthesizer = SynthesisEngine(self.config, self.client)

    def generate(
        self,
        query: str,
        retrieval_result: RetrievalResult,
        history: Optional[List[dict]] = None,
    ) -> GenerationResult:
        """
        Full generation pipeline for a single query.

        Args:
            query: original user query
            retrieval_result: output of RetrievalEngine.retrieve()
            history: conversation history as list of {role, content} dicts.
                     Injected into GPT-4o messages so it can answer follow-ups.

        Returns:
            GenerationResult with answer, citations, confidence, and stats
        """
        chunks = retrieval_result.chunks
        history = history or []

        # ── 1. Insufficient context check ─────────────────────────────────────
        if not chunks or max(c.cohere_score for c in chunks) < SUFFICIENT_CONTEXT_THRESHOLD:
            logger.warning("Insufficient context — returning fallback response")
            return GenerationResult(
                answer=FALLBACK_ANSWER,
                citations=[],
                synthesis_mode="none",
                answer_confidence="low",
                has_sufficient_context=False,
                fallback_triggered=True,
                chunks_used=0,
                tokens_used=0,
                cost_usd=0.0,
            )

        # ── 2. Build citation context ──────────────────────────────────────────
        context_block, all_citations = build_citation_context(chunks)
        chunk_texts = [c.context_text for c in chunks]

        # ── 3. Auto-select synthesis mode ─────────────────────────────────────
        mode = select_synthesis_mode(
            context_block=context_block,
            query=query,
            num_chunks=len(chunks),
        )
        logger.info(f"Synthesis mode: {mode} | chunks: {len(chunks)}")

        # ── 4. Synthesize answer ───────────────────────────────────────────────
        answer, tokens_used = self.synthesizer.synthesize(
            query=query,
            context_block=context_block,
            mode=mode,
            chunk_texts=chunk_texts,
            history=history,
        )

        # ── 5. Extract used citations ──────────────────────────────────────────
        used_citations = extract_used_citations(answer, all_citations)

        # ── 6. Compute answer confidence ───────────────────────────────────────
        answer_confidence = compute_answer_confidence(used_citations)

        cost = estimate_cost(tokens_used)
        logger.info(
            f"Generation complete | mode={mode} | tokens={tokens_used} | "
            f"cost=${cost:.4f} | confidence={answer_confidence} | "
            f"citations={len(used_citations)}"
        )

        return GenerationResult(
            answer=answer,
            citations=used_citations,
            synthesis_mode=mode,
            answer_confidence=answer_confidence,
            has_sufficient_context=True,
            fallback_triggered=False,
            chunks_used=len(chunks),
            tokens_used=tokens_used,
            cost_usd=cost,
        )