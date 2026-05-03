"""Types for the generation module."""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Citation:
    """A single source citation tied to a chunk used in the answer."""
    index: int                  # [1], [2], etc.
    source: str                 # file_name
    page: Optional[int]         # page number if available
    cohere_score: float         # relevance score from Element 4
    confidence: str             # high / medium / low
    excerpt: str                # first 120 chars of chunk for reference


@dataclass
class GenerationResult:
    """
    Output of GenerationEngine. Passed to Element 7 (Streamlit UI).

    answer:              final answer text with inline [N] citation markers
    citations:           numbered list of sources used
    synthesis_mode:      compact / refine / tree_summarize
    answer_confidence:   overall confidence — derived from avg Cohere score of cited chunks
    has_sufficient_context: False if no chunk met the relevance threshold
    fallback_triggered:  True if canned "insufficient context" response was returned
    chunks_used:         how many chunks made it into the prompt
    tokens_used:         total tokens across all GPT-4o calls
    cost_usd:            estimated cost
    """
    answer: str
    citations: List[Citation]
    synthesis_mode: str
    answer_confidence: str          # high / medium / low
    has_sufficient_context: bool
    fallback_triggered: bool
    chunks_used: int
    tokens_used: int = 0
    cost_usd: float = 0.0

    def formatted_answer(self) -> str:
        """Return answer + formatted footnote citations."""
        if not self.citations:
            return self.answer

        lines = [self.answer, "", "─" * 40, "Sources:"]
        for c in self.citations:
            page_str = f", page {c.page}" if c.page else ""
            lines.append(
                f"[{c.index}] {c.source}{page_str} "
                f"— relevance: {c.cohere_score:.3f} ({c.confidence} confidence)"
            )
        return "\n".join(lines)