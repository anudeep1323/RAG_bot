"""
Citation management for Element 5.

Responsibilities:
1. Build numbered citation context — labels each chunk [1], [2]... with
   confidence level so GPT-4o can reference them inline and hedge appropriately
2. Parse citations from the generated answer — extracts which [N] markers
   appear in the response and maps them back to source chunks
3. Compute overall answer confidence from cited chunk scores
"""

from __future__ import annotations

import re
from typing import List, Tuple

from rag_bot.retrieval.types import RetrievedChunk
from rag_bot.generation.types import Citation


# Cohere score thresholds (mirrors RetrievedChunk.confidence)
HIGH_THRESHOLD = 0.7
MEDIUM_THRESHOLD = 0.4

# GPT-4o cost per 1M tokens (blended input+output)
GPT4O_COST_PER_1M = 5.00


def build_citation_context(chunks: List[RetrievedChunk]) -> Tuple[str, List[Citation]]:
    """
    Build the numbered context block passed to GPT-4o.

    Each chunk is labeled [N] with its confidence level so the LLM
    knows how much to trust each source:

        [1] (high confidence, page 5):
        The corona is heated by shock waves...

        [2] (medium confidence, page 3):
        Magnetic reconnection may also contribute...

    Returns:
        context_block: formatted string for the prompt
        citations: list of Citation objects (index, source, page, score, excerpt)
    """
    parts = []
    citations = []

    for i, chunk in enumerate(chunks, 1):
        confidence = chunk.confidence
        page = chunk.child_node.metadata.get("page_number")
        source = (
            chunk.child_node.metadata.get("file_name") or
            chunk.child_node.metadata.get("filename") or
            "unknown"
        )
        text = chunk.context_text

        # Header line tells LLM confidence level — it will hedge low-confidence sources
        page_str = f", page {page}" if page else ""
        header = f"[{i}] ({confidence} confidence{page_str}):"
        parts.append(f"{header}\n{text}")

        citations.append(Citation(
            index=i,
            source=source,
            page=int(page) if page else None,
            cohere_score=chunk.cohere_score,
            confidence=confidence,
            excerpt=text[:120].replace("\n", " "),
        ))

    context_block = "\n\n".join(parts)
    return context_block, citations


def extract_used_citations(answer: str, all_citations: List[Citation]) -> List[Citation]:
    """
    Parse which [N] markers appear in the generated answer.
    Returns only citations that were actually referenced.
    """
    used_indices = set(int(m) for m in re.findall(r'\[(\d+)\]', answer))
    return [c for c in all_citations if c.index in used_indices]


def compute_answer_confidence(citations: List[Citation]) -> str:
    """
    Compute overall answer confidence from cited chunk scores.
    Uses the average Cohere score of actually-cited chunks.
    """
    if not citations:
        return "low"
    avg_score = sum(c.cohere_score for c in citations) / len(citations)
    if avg_score >= HIGH_THRESHOLD:
        return "high"
    elif avg_score >= MEDIUM_THRESHOLD:
        return "medium"
    return "low"


def estimate_tokens(text: str) -> int:
    """Rough token estimate — 1 token ≈ 4 characters."""
    return len(text) // 4


def estimate_cost(tokens: int) -> float:
    return (tokens / 1_000_000) * GPT4O_COST_PER_1M