"""
RAGAS evaluation — automated RAG pipeline scoring.

RAGAS (Retrieval Augmented Generation Assessment) scores four dimensions:

faithfulness      — Is the answer grounded in the retrieved context?
                    Computed by: GPT-4o checks each claim in the answer against
                    the context. Claims not supported = hallucinations.
                    Formula: supported_claims / total_claims

answer_relevance  — Does the answer actually address the question?
                    Computed by: GPT-4o generates N questions from the answer,
                    checks how similar they are to the original question.
                    Formula: avg cosine similarity of generated questions to original

context_precision — Are the retrieved chunks relevant to the question?
                    Computed by: for each chunk, GPT-4o judges relevance (0/1).
                    Precision@k penalizes irrelevant chunks ranked highly.
                    Formula: Σ(precision@k * relevant_at_k) / total_relevant

context_recall    — Did retrieval find all chunks needed to answer?
                    Computed by: GPT-4o checks each sentence in the expected
                    answer against retrieved chunks.
                    Formula: sentences_attributable / total_sentences

We use the ragas library which handles all of this automatically.
We wrap it to fit our pipeline's data structures.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from rag_bot.evaluation.types import TestCase, TestCaseResult
from rag_bot.generation.types import GenerationResult
from rag_bot.logger import get_logger
from rag_bot.retrieval.types import RetrievalResult

logger = get_logger(__name__)


def compute_ragas_scores(
    question: str,
    answer: str,
    contexts: List[str],
    ground_truth: Optional[str] = None,
) -> dict:
    """
    Compute RAGAS scores for a single question/answer/context triple.

    Uses the ragas library. Falls back to neutral scores (0.5) if ragas
    is not installed or computation fails.

    Returns dict with keys: faithfulness, answer_relevance,
                            context_precision, context_recall
    """
    try:
        from ragas import evaluate
        from ragas.metrics.collections import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        )
        from datasets import Dataset

        # RAGAS expects a HuggingFace Dataset
        data = {
            "question": [question],
            "answer": [answer],
            "contexts": [contexts],
        }
        if ground_truth:
            data["ground_truth"] = [ground_truth]
            metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
        else:
            # context_recall requires ground_truth — skip if not provided
            metrics = [faithfulness, answer_relevancy, context_precision]

        dataset = Dataset.from_dict(data)
        result = evaluate(dataset, metrics=metrics)

        scores = {
            "faithfulness": float(result.get("faithfulness", 0.5)),
            "answer_relevance": float(result.get("answer_relevancy", 0.5)),
            "context_precision": float(result.get("context_precision", 0.5)),
            "context_recall": float(result.get("context_recall", 0.5))
            if ground_truth else 0.5,
        }
        return scores

    except ImportError:
        logger.warning("ragas not installed — using neutral fallback scores. pip install ragas")
        return _fallback_scores(question, answer, contexts)
    except Exception as e:
        logger.error(f"RAGAS evaluation failed: {e} — using fallback scores")
        return _fallback_scores(question, answer, contexts)


def _fallback_scores(question: str, answer: str, contexts: List[str]) -> dict:
    """
    Lightweight fallback scoring when ragas is unavailable.
    Uses simple heuristics — not a replacement for real RAGAS.

    faithfulness      — keyword overlap between answer and contexts
    answer_relevance  — keyword overlap between answer and question
    context_precision — avg length-normalized score (longer = more content)
    context_recall    — rough estimate based on context coverage
    """
    # Keyword overlap faithfulness
    answer_words = set(answer.lower().split())
    context_words = set(" ".join(contexts).lower().split())
    common = answer_words & context_words
    faithfulness = min(1.0, len(common) / max(len(answer_words), 1))

    # Question-answer relevance
    question_words = set(question.lower().split())
    qa_common = answer_words & question_words
    answer_relevance = min(1.0, len(qa_common) / max(len(question_words), 1))

    # Context precision — penalize if no contexts
    context_precision = min(1.0, len(contexts) * 0.25) if contexts else 0.0

    # Context recall — rough estimate
    context_recall = min(1.0, sum(len(c) for c in contexts) / 2000)

    logger.debug(
        f"Fallback scores — faithfulness={faithfulness:.2f}, "
        f"relevance={answer_relevance:.2f}, "
        f"precision={context_precision:.2f}, "
        f"recall={context_recall:.2f}"
    )

    return {
        "faithfulness": faithfulness,
        "answer_relevance": answer_relevance,
        "context_precision": context_precision,
        "context_recall": context_recall,
    }


def build_test_case_result(
    test_case: TestCase,
    retrieval_result: RetrievalResult,
    generation_result: GenerationResult,
) -> TestCaseResult:
    """
    Run RAGAS scoring and build a TestCaseResult for a single test case.
    """
    contexts = retrieval_result.contexts  # list of context strings

    scores = compute_ragas_scores(
        question=test_case.question,
        answer=generation_result.answer,
        contexts=contexts,
        ground_truth=test_case.expected_answer,
    )

    return TestCaseResult(
        test_case=test_case,
        generated_answer=generation_result.answer,
        retrieved_chunks=len(retrieval_result.chunks),
        faithfulness=scores["faithfulness"],
        answer_relevance=scores["answer_relevance"],
        context_precision=scores["context_precision"],
        context_recall=scores["context_recall"],
        synthesis_mode=generation_result.synthesis_mode,
        answer_confidence=generation_result.answer_confidence,
        fallback_triggered=generation_result.fallback_triggered,
        cost_usd=generation_result.cost_usd,
    )