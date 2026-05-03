"""
EvaluationEngine — Element 6 of the RAG pipeline.

Runs the full pipeline (retrieval + generation) on a test set,
scores each result with RAGAS, and produces an EvaluationResult
with aggregate metrics and per-case breakdowns.

Usage:
    engine = EvaluationEngine(retriever, generator)
    result = engine.evaluate(document_sample, test_cases)
    print(result.summary())
"""

from __future__ import annotations

import logging
import statistics
from typing import List, Optional

from openai import OpenAI

from rag_bot.config import get_config
from rag_bot.evaluation.ragas_eval import build_test_case_result
from rag_bot.evaluation.test_cases import (
    FALLBACK_TEST_CASES,
    generate_test_cases,
)
from rag_bot.evaluation.types import EvaluationResult, TestCase, TestCaseResult
from rag_bot.generation.engine import GenerationEngine
from rag_bot.logger import get_logger
from rag_bot.retrieval.engine import RetrievalEngine

logger = get_logger(__name__)

# Minimum acceptable scores — cases below these thresholds count as failed
PASS_THRESHOLDS = {
    "faithfulness": 0.5,
    "answer_relevance": 0.5,
    "context_precision": 0.4,
}


class EvaluationEngine:
    """
    Orchestrates evaluation of the full RAG pipeline.

    Usage:
        eval_engine = EvaluationEngine(retriever, generator)

        # Auto-generate test cases from document
        result = eval_engine.evaluate(document_sample=text)

        # Or provide your own test cases
        result = eval_engine.evaluate(test_cases=my_cases)

        print(result.summary())
    """

    def __init__(
        self,
        retriever: RetrievalEngine,
        generator: GenerationEngine,
        openai_client: Optional[OpenAI] = None,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.client = openai_client or OpenAI(api_key=get_config().openai_api_key)

    def evaluate(
        self,
        document_sample: Optional[str] = None,
        test_cases: Optional[List[TestCase]] = None,
    ) -> EvaluationResult:
        """
        Run evaluation on a set of test cases.

        If test_cases not provided, generates them from document_sample.
        If document_sample also not provided, uses fallback generic cases.
        """
        # ── Build test cases ──────────────────────────────────────────────────
        if test_cases is None:
            if document_sample:
                logger.info("Generating test cases from document sample...")
                test_cases = generate_test_cases(
                    document_sample=document_sample,
                    client=self.client,
                )
            else:
                logger.warning("No document sample or test cases — using fallback cases")
                test_cases = FALLBACK_TEST_CASES

        logger.info(f"Running evaluation on {len(test_cases)} test cases")

        # ── Run each test case ────────────────────────────────────────────────
        per_case_results: List[TestCaseResult] = []
        total_cost = 0.0

        for i, tc in enumerate(test_cases, 1):
            logger.info(f"Test case {i}/{len(test_cases)}: [{tc.category}] {tc.question[:60]}...")
            try:
                retrieval_result = self.retriever.retrieve(tc.question)
                generation_result = self.generator.generate(tc.question, retrieval_result)
                case_result = build_test_case_result(tc, retrieval_result, generation_result)
                total_cost += generation_result.cost_usd
            except Exception as e:
                logger.error(f"Test case {i} failed: {e}")
                case_result = TestCaseResult(
                    test_case=tc,
                    generated_answer="",
                    retrieved_chunks=0,
                    faithfulness=0.0,
                    answer_relevance=0.0,
                    context_precision=0.0,
                    context_recall=0.0,
                    synthesis_mode="none",
                    answer_confidence="low",
                    fallback_triggered=True,
                    cost_usd=0.0,
                    error=str(e),
                )
            per_case_results.append(case_result)

        # ── Aggregate metrics ─────────────────────────────────────────────────
        return self._aggregate(per_case_results, total_cost)

    def _aggregate(
        self,
        results: List[TestCaseResult],
        total_cost: float,
    ) -> EvaluationResult:
        """Compute aggregate metrics from per-case results."""
        if not results:
            return EvaluationResult()

        faithfulness_scores = [r.faithfulness for r in results]
        relevance_scores = [r.answer_relevance for r in results]
        precision_scores = [r.context_precision for r in results]
        recall_scores = [r.context_recall for r in results]

        avg_faithfulness = statistics.mean(faithfulness_scores)
        avg_relevance = statistics.mean(relevance_scores)
        avg_precision = statistics.mean(precision_scores)
        avg_recall = statistics.mean(recall_scores)

        # A case passes if it meets all thresholds and didn't fallback
        passed = sum(
            1 for r in results
            if not r.fallback_triggered
            and r.faithfulness >= PASS_THRESHOLDS["faithfulness"]
            and r.answer_relevance >= PASS_THRESHOLDS["answer_relevance"]
            and r.context_precision >= PASS_THRESHOLDS["context_precision"]
        )
        failed = len(results) - passed
        fallback_count = sum(1 for r in results if r.fallback_triggered)

        # Per-category breakdown
        per_category: dict = {}
        categories = set(r.test_case.category for r in results)
        for cat in categories:
            cat_results = [r for r in results if r.test_case.category == cat]
            per_category[cat] = {
                "faithfulness": statistics.mean(r.faithfulness for r in cat_results),
                "answer_relevance": statistics.mean(r.answer_relevance for r in cat_results),
                "count": len(cat_results),
            }

        return EvaluationResult(
            faithfulness=avg_faithfulness,
            answer_relevance=avg_relevance,
            context_precision=avg_precision,
            context_recall=avg_recall,
            hallucination_rate=1.0 - avg_faithfulness,
            pass_rate=passed / len(results),
            test_cases_run=len(results),
            passed=passed,
            failed=failed,
            fallback_count=fallback_count,
            total_cost_usd=total_cost,
            per_case_results=results,
            per_category=per_category,
        )