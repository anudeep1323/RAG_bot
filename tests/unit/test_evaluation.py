"""
Unit tests for Element 6 — Evaluation module.
All external calls mocked. 16 tests.
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch
from llama_index.core.schema import TextNode

from rag_bot.evaluation.types import TestCase, TestCaseResult, EvaluationResult
from rag_bot.evaluation.ragas_eval import (
    _fallback_scores,
    build_test_case_result,
)
from rag_bot.evaluation.test_cases import FALLBACK_TEST_CASES
from rag_bot.evaluation.engine import EvaluationEngine, PASS_THRESHOLDS
from rag_bot.generation.types import GenerationResult, Citation
from rag_bot.retrieval.types import (
    RetrievedChunk, RetrievalResult, QueryVariants, RetrievalStats
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def make_chunk(text: str = "The corona is heated by shock waves.", score: float = 0.85) -> RetrievedChunk:
    node = TextNode(
        text=text, id_="n1",
        metadata={"page_number": 5, "file_name": "doc.pdf", "content_type": "text"}
    )
    return RetrievedChunk(
        child_node=node, parent_node=None,
        cohere_score=score, vector_rank=0, bm25_rank=0,
        rrf_score=0.05, query_variant="original", collection_name="prose",
    )


def make_retrieval_result(chunks=None) -> RetrievalResult:
    actual_chunks = [make_chunk()] if chunks is None else chunks
    return RetrievalResult(
        chunks=actual_chunks,
        query_variants=QueryVariants(
            original="test", rephrasings=[], hyde_document="hyp"
        ),
        stats=RetrievalStats(),
    )


def make_generation_result(
    answer: str = "The corona is heated by shock waves [1].",
    fallback: bool = False,
    cost: float = 0.005,
) -> GenerationResult:
    return GenerationResult(
        answer=answer,
        citations=[Citation(1, "doc.pdf", 5, 0.85, "high", "excerpt")],
        synthesis_mode="compact",
        answer_confidence="high",
        has_sufficient_context=not fallback,
        fallback_triggered=fallback,
        chunks_used=0 if fallback else 1,
        tokens_used=200,
        cost_usd=cost,
    )


@pytest.fixture
def mock_retriever():
    retriever = MagicMock()
    retriever.retrieve.return_value = make_retrieval_result()
    return retriever


@pytest.fixture
def mock_generator():
    generator = MagicMock()
    generator.generate.return_value = make_generation_result()
    return generator


# ── types.py tests ────────────────────────────────────────────────────────────

class TestEvaluationResult:
    def test_summary_contains_key_metrics(self):
        result = EvaluationResult(
            faithfulness=0.85,
            answer_relevance=0.80,
            context_precision=0.75,
            context_recall=0.70,
            hallucination_rate=0.15,
            pass_rate=0.80,
            test_cases_run=5,
            passed=4,
            failed=1,
        )
        summary = result.summary()
        assert "0.850" in summary
        assert "0.800" in summary
        assert "5" in summary

    def test_default_values_are_zero(self):
        result = EvaluationResult()
        assert result.faithfulness == 0.0
        assert result.test_cases_run == 0
        assert result.per_case_results == []


class TestTestCase:
    def test_default_category_is_general(self):
        tc = TestCase(question="What is the main topic?")
        assert tc.category == "general"

    def test_expected_answer_optional(self):
        tc = TestCase(question="What is the main topic?")
        assert tc.expected_answer is None


# ── ragas_eval.py tests ───────────────────────────────────────────────────────

class TestFallbackScores:
    def test_perfect_overlap_gives_high_faithfulness(self):
        context = ["The corona is heated by shock waves."]
        scores = _fallback_scores("what heats corona?", "The corona is heated by shock waves.", context)
        assert scores["faithfulness"] > 0.5

    def test_no_overlap_gives_low_scores(self):
        scores = _fallback_scores("what heats corona?", "completely unrelated answer xyz", [])
        assert scores["faithfulness"] < 0.5
        assert scores["context_precision"] == 0.0

    def test_returns_all_four_keys(self):
        scores = _fallback_scores("q", "a", ["ctx"])
        assert set(scores.keys()) == {"faithfulness", "answer_relevance", "context_precision", "context_recall"}

    def test_scores_bounded_0_to_1(self):
        scores = _fallback_scores("test question", "test answer with many words", ["test context with many words"])
        for v in scores.values():
            assert 0.0 <= v <= 1.0


class TestBuildTestCaseResult:
    def test_builds_result_with_correct_fields(self):
        tc = TestCase(question="What causes heating?", category="conceptual")
        retrieval = make_retrieval_result()
        generation = make_generation_result()
        result = build_test_case_result(tc, retrieval, generation)
        assert result.test_case == tc
        assert result.generated_answer == generation.answer
        assert result.retrieved_chunks == 1
        assert result.synthesis_mode == "compact"
        assert result.fallback_triggered is False

    def test_fallback_result_has_zero_chunks(self):
        tc = TestCase(question="test")
        retrieval = make_retrieval_result(chunks=[])
        generation = make_generation_result(fallback=True)
        result = build_test_case_result(tc, retrieval, generation)
        assert result.fallback_triggered is True
        assert result.retrieved_chunks == 0


# ── test_cases.py tests ───────────────────────────────────────────────────────

class TestFallbackTestCases:
    def test_has_five_fallback_cases(self):
        assert len(FALLBACK_TEST_CASES) == 5

    def test_covers_multiple_categories(self):
        categories = {tc.category for tc in FALLBACK_TEST_CASES}
        assert len(categories) >= 3

    def test_all_have_questions(self):
        for tc in FALLBACK_TEST_CASES:
            assert len(tc.question) > 10


# ── engine.py tests ───────────────────────────────────────────────────────────

class TestEvaluationEngine:
    def test_uses_fallback_cases_when_no_input(self, mock_retriever, mock_generator):
        engine = EvaluationEngine(mock_retriever, mock_generator)
        result = engine.evaluate()
        assert result.test_cases_run == len(FALLBACK_TEST_CASES)

    def test_runs_provided_test_cases(self, mock_retriever, mock_generator):
        engine = EvaluationEngine(mock_retriever, mock_generator)
        cases = [TestCase("q1", category="factual"), TestCase("q2", category="factual")]
        result = engine.evaluate(test_cases=cases)
        assert result.test_cases_run == 2

    def test_counts_fallbacks(self, mock_retriever, mock_generator):
        mock_generator.generate.return_value = make_generation_result(fallback=True)
        engine = EvaluationEngine(mock_retriever, mock_generator)
        result = engine.evaluate(test_cases=[TestCase("q")])
        assert result.fallback_count == 1

    def test_pass_rate_computed_correctly(self, mock_retriever, mock_generator):
        engine = EvaluationEngine(mock_retriever, mock_generator)
        cases = [TestCase("q1"), TestCase("q2")]
        result = engine.evaluate(test_cases=cases)
        assert 0.0 <= result.pass_rate <= 1.0

    def test_handles_pipeline_error_gracefully(self, mock_retriever, mock_generator):
        mock_retriever.retrieve.side_effect = Exception("retrieval failed")
        engine = EvaluationEngine(mock_retriever, mock_generator)
        result = engine.evaluate(test_cases=[TestCase("q")])
        assert result.test_cases_run == 1
        assert result.per_case_results[0].error is not None

    def test_per_category_breakdown(self, mock_retriever, mock_generator):
        engine = EvaluationEngine(mock_retriever, mock_generator)
        cases = [
            TestCase("q1", category="factual"),
            TestCase("q2", category="summarization"),
        ]
        result = engine.evaluate(test_cases=cases)
        assert "factual" in result.per_category
        assert "summarization" in result.per_category