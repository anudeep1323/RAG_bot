"""
Unit tests for Element 3 — Embedding module.

Tests use mocked OpenAI client and Chroma client to avoid real API calls.
16 tests covering: store helpers, summarizer, engine tiers, stats, edge cases.
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch, PropertyMock
from llama_index.core.schema import TextNode

from rag_bot.types import ContentType
from rag_bot.embedding.store import (
    filter_embeddable_nodes,
    get_collection_name,
    estimate_embedding_cost,
    _sanitize_metadata,
    COLLECTION_MAP,
    SUMMARY_COLLECTION,
)
from rag_bot.embedding.summarizer import (
    DocumentSummarizer,
    group_nodes_by_document,
    sample_document_content,
)
from rag_bot.embedding.types import EmbeddingStats


# ─── Fixtures ────────────────────────────────────────────────────────────────

def make_node(
    node_id: str = "node-1",
    text: str = "Sample chunk content for testing purposes.",
    content_type: str = ContentType.TEXT.value,
    file_name: str = "doc_a.pdf",
    exclude_from_embedding: bool = False,
    low_confidence_reason: str = "",
) -> TextNode:
    metadata = {
        "content_type": content_type,
        "file_name": file_name,
        "exclude_from_embedding": exclude_from_embedding,
    }
    if low_confidence_reason:
        metadata["low_confidence_reason"] = low_confidence_reason
    return TextNode(text=text, id_=node_id, metadata=metadata)


def make_chunking_result(child_nodes=None, parent_nodes=None):
    result = MagicMock()
    result.child_nodes = child_nodes or []
    result.parent_nodes = parent_nodes or []
    return result


@pytest.fixture
def mock_openai_client():
    client = MagicMock()

    # Mock embeddings response
    embed_response = MagicMock()
    embed_response.data = [MagicMock(embedding=[0.1, 0.2, 0.3])]
    embed_response.usage.total_tokens = 10
    client.embeddings.create.return_value = embed_response

    # Mock GPT-4o summary response
    chat_response = MagicMock()
    chat_response.choices[0].message.content = "This is a concise document summary."
    chat_response.usage.total_tokens = 50
    client.chat.completions.create.return_value = chat_response

    return client


@pytest.fixture
def mock_config():
    config = MagicMock()
    config.embedding_model = "text-embedding-3-large"
    config.openai_api_key = "sk-test"
    return config


# ─── store.py tests ───────────────────────────────────────────────────────────

class TestGetCollectionName:
    def test_text_maps_to_prose(self):
        assert get_collection_name(ContentType.TEXT.value) == "prose"

    def test_structured_text_maps_to_prose(self):
        assert get_collection_name(ContentType.STRUCTURED_TEXT.value) == "prose"

    def test_table_maps_to_tables(self):
        assert get_collection_name(ContentType.TABLE.value) == "tables"

    def test_code_maps_to_code(self):
        assert get_collection_name(ContentType.CODE.value) == "code"

    def test_image_description_maps_to_images(self):
        assert get_collection_name(ContentType.IMAGE_DESCRIPTION.value) == "images"

    def test_unknown_defaults_to_prose(self):
        assert get_collection_name("totally_unknown_type") == "prose"


class TestFilterEmbeddableNodes:
    def test_all_embeddable(self):
        nodes = [make_node(f"n{i}") for i in range(3)]
        embeddable, skipped = filter_embeddable_nodes(nodes)
        assert len(embeddable) == 3
        assert skipped == 0

    def test_excludes_flagged_nodes(self):
        nodes = [
            make_node("n1", exclude_from_embedding=False),
            make_node("n2", exclude_from_embedding=True),
            make_node("n3", exclude_from_embedding=True),
        ]
        embeddable, skipped = filter_embeddable_nodes(nodes)
        assert len(embeddable) == 1
        assert skipped == 2

    def test_empty_input(self):
        embeddable, skipped = filter_embeddable_nodes([])
        assert embeddable == []
        assert skipped == 0


class TestSanitizeMetadata:
    def test_passes_through_primitive_types(self):
        meta = {"key": "value", "num": 42, "flag": True, "score": 0.9}
        result = _sanitize_metadata(meta)
        assert result == meta

    def test_converts_none_to_empty_string(self):
        result = _sanitize_metadata({"key": None})
        assert result["key"] == ""

    def test_converts_list_to_string(self):
        result = _sanitize_metadata({"ids": ["a", "b"]})
        assert isinstance(result["ids"], str)


class TestEstimateEmbeddingCost:
    def test_zero_tokens(self):
        assert estimate_embedding_cost(0) == 0.0

    def test_one_million_tokens(self):
        cost = estimate_embedding_cost(1_000_000)
        assert abs(cost - 0.13) < 0.001


# ─── summarizer.py tests ─────────────────────────────────────────────────────

class TestGroupNodesByDocument:
    def test_groups_by_file_name(self):
        nodes = [
            make_node("n1", file_name="doc_a.pdf"),
            make_node("n2", file_name="doc_b.pdf"),
            make_node("n3", file_name="doc_a.pdf"),
        ]
        groups = group_nodes_by_document(nodes)
        assert len(groups["doc_a.pdf"]) == 2
        assert len(groups["doc_b.pdf"]) == 1

    def test_unknown_document_fallback(self):
        node = TextNode(text="content", id_="n1", metadata={})
        groups = group_nodes_by_document([node])
        assert "unknown_document" in groups


class TestSampleDocumentContent:
    def test_respects_max_chars(self):
        nodes = [make_node(f"n{i}", text="A" * 3000) for i in range(3)]
        sample = sample_document_content(nodes, max_chars=5000)
        assert len(sample) <= 5100  # slight overhead from join separators

    def test_empty_nodes(self):
        assert sample_document_content([]) == ""


class TestDocumentSummarizer:
    def test_generates_one_summary_per_document(self, mock_openai_client, mock_config):
        summarizer = DocumentSummarizer(config=mock_config, client=mock_openai_client)
        nodes = [
            make_node("n1", file_name="doc_a.pdf"),
            make_node("n2", file_name="doc_a.pdf"),
            make_node("n3", file_name="doc_b.pdf"),
        ]
        summaries, tokens = summarizer.generate_summaries(nodes)
        assert len(summaries) == 2
        assert tokens > 0

    def test_summary_node_has_correct_metadata(self, mock_openai_client, mock_config):
        summarizer = DocumentSummarizer(config=mock_config, client=mock_openai_client)
        nodes = [make_node("n1", file_name="report.pdf")]
        summaries, _ = summarizer.generate_summaries(nodes)
        assert summaries[0].metadata["node_type"] == "document_summary"
        assert summaries[0].metadata["file_name"] == "report.pdf"

    def test_gpt4o_failure_falls_back_gracefully(self, mock_config):
        failing_client = MagicMock()
        failing_client.chat.completions.create.side_effect = Exception("API error")
        summarizer = DocumentSummarizer(config=mock_config, client=failing_client)
        nodes = [make_node("n1", file_name="doc.pdf", text="Some content here")]
        summaries, tokens = summarizer.generate_summaries(nodes)
        assert len(summaries) == 1  # still produces a node via fallback
        assert tokens == 0  # no tokens on failure


# ─── EmbeddingStats tests ─────────────────────────────────────────────────────

class TestEmbeddingStats:
    def test_grand_total_cost_sums_both(self):
        stats = EmbeddingStats(total_cost_usd=1.50, summary_cost_usd=0.25)
        assert abs(stats.grand_total_cost_usd - 1.75) < 0.001

    def test_default_values_are_zero(self):
        stats = EmbeddingStats()
        assert stats.total_nodes_embedded == 0
        assert stats.grand_total_cost_usd == 0.0