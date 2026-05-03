"""Types for the evaluation module."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class TestCase:
    """
    A single evaluation test case.
    Generic enough to reuse across any document.
    """
    question: str
    expected_answer: Optional[str] = None       # None = RAGAS scores automatically
    expected_sources: List[str] = field(default_factory=list)  # expected file names
    category: str = "general"                   # factual / summarization / comparison / numerical


@dataclass
class TestCaseResult:
    """Result of running a single test case through the full pipeline."""
    test_case: TestCase
    generated_answer: str
    retrieved_chunks: int
    faithfulness: float
    answer_relevance: float
    context_precision: float
    context_recall: float
    synthesis_mode: str
    answer_confidence: str
    fallback_triggered: bool
    cost_usd: float
    error: Optional[str] = None


@dataclass
class EvaluationResult:
    """
    Aggregate evaluation result across all test cases.

    RAGAS metrics (0-1, higher is better):
        faithfulness       — answer grounded in context (hallucination detector)
        answer_relevance   — answer addresses the question
        context_precision  — retrieved chunks are relevant
        context_recall     — all needed chunks were retrieved

    Derived:
        hallucination_rate — 1 - faithfulness
        pass_rate          — fraction of cases above min thresholds
    """
    faithfulness: float = 0.0
    answer_relevance: float = 0.0
    context_precision: float = 0.0
    context_recall: float = 0.0
    hallucination_rate: float = 0.0
    pass_rate: float = 0.0
    test_cases_run: int = 0
    passed: int = 0
    failed: int = 0
    fallback_count: int = 0
    total_cost_usd: float = 0.0
    per_case_results: List[TestCaseResult] = field(default_factory=list)
    per_category: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [
            "═" * 50,
            "  Evaluation Results",
            "═" * 50,
            f"  Test cases run:    {self.test_cases_run}",
            f"  Passed:            {self.passed} ({self.pass_rate:.0%})",
            f"  Failed:            {self.failed}",
            f"  Fallbacks:         {self.fallback_count}",
            "─" * 50,
            f"  Faithfulness:      {self.faithfulness:.3f}",
            f"  Answer relevance:  {self.answer_relevance:.3f}",
            f"  Context precision: {self.context_precision:.3f}",
            f"  Context recall:    {self.context_recall:.3f}",
            f"  Hallucination rate:{self.hallucination_rate:.3f}",
            "─" * 50,
            f"  Total cost:        ${self.total_cost_usd:.4f}",
            "═" * 50,
        ]
        return "\n".join(lines)