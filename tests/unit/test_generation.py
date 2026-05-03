"""
Unit tests for Element 5 — Generation module.
All OpenAI calls mocked. 16 tests.
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch
from llama_index.core.schema import TextNode

from rag_bot.generation.types import GenerationResult, Citation
from rag_bot.generation.citations import (
    build_citation_context,
    compute_answer_confidence,
    extract_used_citations,
    estimate_tokens,
    estimate_cost,
)
from rag_bot.generation.synthesizer import select_synthesis_mode
from rag_bot.retrieval.types import RetrievedChunk, RetrievalResult, QueryVariants, RetrievalStats


# ── Fixtures ──────────────────────────────────────────────────────────────────

def make_chunk(
    node_id: str = "n1",
    text: str = "The corona is heated by shock waves and small-scale currents.",
    cohere_score: float = 0.85,
    page: int = 5,
    file_name: str = "corona.pdf",
) -> RetrievedChunk:
    node = TextNode(
        text=text,
        id_=node_id,
        metadata={"page_number": page, "file_name": file_name, "content_type": "text"},
    )
    return RetrievedChunk(
        child_node=node,
        parent_node=None,
        cohere_score=cohere_score,
        vector_rank=0,
        bm25_rank=0,
        rrf_score=0.05,
        query_variant="original",
        collection_name="prose",
    )


def make_retrieval_result(chunks=None) -> RetrievalResult:
    if chunks is None:
        chunks = [make_chunk()]
    return RetrievalResult(
        chunks=chunks,
        query_variants=QueryVariants(
            original="test query",
            rephrasings=[],
            hyde_document="hypothetical answer",
        ),
        stats=RetrievalStats(),
    )


@pytest.fixture
def mock_openai_client():
    client = MagicMock()
    response = MagicMock()
    response.choices[0].message.content = (
        "The corona is heated by shock waves [1] and small-scale currents [2]."
    )
    response.usage.total_tokens = 350
    client.chat.completions.create.return_value = response
    return client


@pytest.fixture
def mock_config():
    config = MagicMock()
    config.model = "gpt-4o"
    config.temperature = 0.0
    config.max_tokens = 1500
    config.system_prompt = "Answer using only provided context."
    return config


# ── types.py tests ────────────────────────────────────────────────────────────

class TestGenerationResult:
    def test_formatted_answer_includes_citations(self):
        citation = Citation(
            index=1, source="corona.pdf", page=5,
            cohere_score=0.882, confidence="high",
            excerpt="The corona is heated..."
        )
        result = GenerationResult(
            answer="The corona is heated by shock waves [1].",
            citations=[citation],
            synthesis_mode="compact",
            answer_confidence="high",
            has_sufficient_context=True,
            fallback_triggered=False,
            chunks_used=1,
        )
        formatted = result.formatted_answer()
        assert "[1]" in formatted
        assert "corona.pdf" in formatted
        assert "page 5" in formatted
        assert "0.882" in formatted

    def test_formatted_answer_no_citations(self):
        result = GenerationResult(
            answer="I don't know.",
            citations=[],
            synthesis_mode="none",
            answer_confidence="low",
            has_sufficient_context=False,
            fallback_triggered=True,
            chunks_used=0,
        )
        assert result.formatted_answer() == "I don't know."


# ── citations.py tests ────────────────────────────────────────────────────────

class TestBuildCitationContext:
    def test_numbers_chunks_correctly(self):
        chunks = [make_chunk("n1"), make_chunk("n2", text="Magnetic reconnection drives jets.")]
        context, citations = build_citation_context(chunks)
        assert "[1]" in context
        assert "[2]" in context
        assert len(citations) == 2

    def test_citation_has_correct_metadata(self):
        chunk = make_chunk("n1", cohere_score=0.9, page=5, file_name="doc.pdf")
        _, citations = build_citation_context([chunk])
        assert citations[0].source == "doc.pdf"
        assert citations[0].page == 5
        assert citations[0].cohere_score == 0.9
        assert citations[0].confidence == "high"

    def test_confidence_label_in_context(self):
        chunk = make_chunk("n1", cohere_score=0.9)
        context, _ = build_citation_context([chunk])
        assert "high confidence" in context

    def test_low_confidence_labeled(self):
        chunk = make_chunk("n1", cohere_score=0.2)
        context, _ = build_citation_context([chunk])
        assert "low confidence" in context


class TestExtractUsedCitations:
    def test_extracts_referenced_indices(self):
        citations = [
            Citation(1, "doc.pdf", 1, 0.9, "high", "excerpt 1"),
            Citation(2, "doc.pdf", 2, 0.8, "high", "excerpt 2"),
            Citation(3, "doc.pdf", 3, 0.7, "high", "excerpt 3"),
        ]
        answer = "The answer references [1] and [3] but not the second source."
        used = extract_used_citations(answer, citations)
        assert len(used) == 2
        assert used[0].index == 1
        assert used[1].index == 3

    def test_returns_empty_if_no_citations(self):
        citations = [Citation(1, "doc.pdf", 1, 0.9, "high", "excerpt")]
        used = extract_used_citations("No citations here.", citations)
        assert used == []


class TestComputeAnswerConfidence:
    def test_high_confidence_from_high_scores(self):
        citations = [
            Citation(1, "doc.pdf", 1, 0.9, "high", ""),
            Citation(2, "doc.pdf", 2, 0.85, "high", ""),
        ]
        assert compute_answer_confidence(citations) == "high"

    def test_medium_confidence(self):
        citations = [Citation(1, "doc.pdf", 1, 0.5, "medium", "")]
        assert compute_answer_confidence(citations) == "medium"

    def test_low_confidence_empty(self):
        assert compute_answer_confidence([]) == "low"

    def test_cost_estimate(self):
        assert estimate_cost(1_000_000) == pytest.approx(5.0)
        assert estimate_cost(0) == 0.0


# ── synthesizer.py tests ──────────────────────────────────────────────────────

class TestSelectSynthesisMode:
    def test_compact_for_short_context(self):
        short_context = "A" * 100  # well under 3000 token threshold
        mode = select_synthesis_mode(short_context, "what causes heating?", 2)
        assert mode == "compact"

    def test_tree_summarize_for_broad_query(self):
        long_context = "A" * 20000  # over threshold
        mode = select_synthesis_mode(long_context, "summarize this document", 5)
        assert mode == "tree_summarize"

    def test_refine_for_long_specific_query(self):
        long_context = "A" * 20000
        mode = select_synthesis_mode(long_context, "what is the enstrophy transport speed?", 5)
        assert mode == "refine"


# ── engine.py tests ───────────────────────────────────────────────────────────

class TestGenerationEngine:
    def test_returns_fallback_when_no_chunks(self, mock_config, mock_openai_client):
        from rag_bot.generation.engine import GenerationEngine
        engine = GenerationEngine(config=mock_config, openai_client=mock_openai_client)
        result = engine.generate("test query", make_retrieval_result(chunks=[]))
        assert result.fallback_triggered is True
        assert result.has_sufficient_context is False
        assert result.chunks_used == 0
        mock_openai_client.chat.completions.create.assert_not_called()

    def test_returns_fallback_for_low_score_chunks(self, mock_config, mock_openai_client):
        from rag_bot.generation.engine import GenerationEngine
        engine = GenerationEngine(config=mock_config, openai_client=mock_openai_client)
        low_chunk = make_chunk("n1", cohere_score=0.05)
        result = engine.generate("test query", make_retrieval_result(chunks=[low_chunk]))
        assert result.fallback_triggered is True

    def test_generates_answer_with_good_chunks(self, mock_config, mock_openai_client):
        from rag_bot.generation.engine import GenerationEngine
        engine = GenerationEngine(config=mock_config, openai_client=mock_openai_client)
        result = engine.generate("What causes coronal heating?", make_retrieval_result())
        assert result.fallback_triggered is False
        assert result.has_sufficient_context is True
        assert len(result.answer) > 0
        assert result.tokens_used == 350
        assert result.synthesis_mode == "compact"

    def test_answer_confidence_computed(self, mock_config, mock_openai_client):
        from rag_bot.generation.engine import GenerationEngine
        engine = GenerationEngine(config=mock_config, openai_client=mock_openai_client)
        result = engine.generate("What causes coronal heating?", make_retrieval_result())
        assert result.answer_confidence in ["high", "medium", "low"]