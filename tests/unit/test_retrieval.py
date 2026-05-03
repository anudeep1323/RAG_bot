"""
Unit tests for Element 4 — Retrieval module.
All external dependencies mocked. 18 tests.
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch
from llama_index.core.schema import TextNode, NodeRelationship, RelatedNodeInfo

from rag_bot.retrieval.types import (
    RetrievedChunk,
    QueryVariants,
    RetrievalStats,
    RetrievalResult,
)
from rag_bot.retrieval.query import QueryProcessor, QUERY_TYPE_COLLECTION_MAP
from rag_bot.retrieval.hybrid import HybridSearcher, RRF_K
from rag_bot.retrieval.reranker import CohereReranker
from rag_bot.retrieval.expander import ParentExpander


# ── Fixtures ──────────────────────────────────────────────────────────────────

def make_node(
    node_id: str = "n1",
    text: str = "Sample content for retrieval testing.",
    content_type: str = "prose",
    file_name: str = "doc.pdf",
    parent_id: str = None,
) -> TextNode:
    metadata = {"content_type": content_type, "file_name": file_name}
    relationships = {}
    if parent_id:
        relationships[NodeRelationship.PARENT] = RelatedNodeInfo(node_id=parent_id)
    return TextNode(text=text, id_=node_id, metadata=metadata, relationships=relationships)


def make_parent_node(node_id: str = "parent-1", text: str = "Full parent context.") -> TextNode:
    return TextNode(text=text, id_=node_id, metadata={"content_type": "prose"})


@pytest.fixture
def mock_openai_client():
    client = MagicMock()
    # classification response
    client.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content="prose"))]
    )
    # embedding response
    client.embeddings.create.return_value = MagicMock(
        data=[MagicMock(embedding=[0.1, 0.2, 0.3])]
    )
    return client


@pytest.fixture
def mock_config():
    config = MagicMock()
    config.embedding_model = "text-embedding-3-large"
    config.rerank_top_k = 5
    return config


@pytest.fixture
def mock_docstore():
    docstore = MagicMock()
    parent = make_parent_node("parent-1")
    docstore.get_document.return_value = parent
    return docstore


# ── types.py tests ────────────────────────────────────────────────────────────

class TestRetrievedChunk:
    def test_context_text_returns_parent_when_available(self):
        child = make_node("c1", text="child text")
        parent = make_parent_node("p1", text="parent text")
        chunk = RetrievedChunk(
            child_node=child, parent_node=parent, cohere_score=0.8,
            vector_rank=1, bm25_rank=2, rrf_score=0.05,
            query_variant="original", collection_name="prose"
        )
        assert chunk.context_text == "parent text"

    def test_context_text_falls_back_to_child(self):
        child = make_node("c1", text="child text")
        chunk = RetrievedChunk(
            child_node=child, parent_node=None, cohere_score=0.8,
            vector_rank=1, bm25_rank=None, rrf_score=0.05,
            query_variant="original", collection_name="prose"
        )
        assert chunk.context_text == "child text"

    def test_confidence_high(self):
        child = make_node()
        chunk = RetrievedChunk(
            child_node=child, parent_node=None, cohere_score=0.75,
            vector_rank=0, bm25_rank=0, rrf_score=0.1,
            query_variant="original", collection_name="prose"
        )
        assert chunk.confidence == "high"

    def test_confidence_medium(self):
        child = make_node()
        chunk = RetrievedChunk(
            child_node=child, parent_node=None, cohere_score=0.5,
            vector_rank=0, bm25_rank=0, rrf_score=0.1,
            query_variant="original", collection_name="prose"
        )
        assert chunk.confidence == "medium"

    def test_confidence_low(self):
        child = make_node()
        chunk = RetrievedChunk(
            child_node=child, parent_node=None, cohere_score=0.05,
            vector_rank=0, bm25_rank=0, rrf_score=0.1,
            query_variant="original", collection_name="prose"
        )
        assert chunk.confidence == "low"


class TestQueryVariants:
    def test_all_text_queries_includes_original_and_rephrasings(self):
        qv = QueryVariants(
            original="what is auth?",
            rephrasings=["how does auth work?", "authentication mechanism", "auth"],
            hyde_document="Authentication is the process of...",
        )
        assert len(qv.all_text_queries) == 4
        assert qv.all_text_queries[0] == "what is auth?"

    def test_hyde_embedding_text_returns_hyde_document(self):
        qv = QueryVariants(
            original="q", rephrasings=[], hyde_document="hypothetical answer"
        )
        assert qv.hyde_embedding_text == "hypothetical answer"


# ── query.py tests ────────────────────────────────────────────────────────────

class TestQueryProcessor:
    def test_classify_returns_valid_type(self, mock_config, mock_openai_client):
        processor = QueryProcessor(mock_config, mock_openai_client)
        result = processor.classify("show me the authentication code")
        assert result in ["code", "table", "broad", "prose"]

    def test_classify_falls_back_to_prose_on_error(self, mock_config):
        failing_client = MagicMock()
        failing_client.chat.completions.create.side_effect = Exception("API error")
        processor = QueryProcessor(mock_config, failing_client)
        assert processor.classify("any query") == "prose"

    def test_get_target_collection_maps_correctly(self, mock_config, mock_openai_client):
        processor = QueryProcessor(mock_config, mock_openai_client)
        assert processor.get_target_collection("code") == "code"
        assert processor.get_target_collection("table") == "tables"
        assert processor.get_target_collection("broad") == "summaries"
        assert processor.get_target_collection("unknown") == "prose"

    def test_process_caches_results(self, mock_config, mock_openai_client):
        mock_openai_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content='{"rephrasings": ["a", "b", "c"]}'))],
            usage=MagicMock(total_tokens=50)
        )
        processor = QueryProcessor(mock_config, mock_openai_client)
        v1 = processor.process("test query")
        v1.cached = False
        v2 = processor.process("test query")
        assert v2.cached is True


# ── hybrid.py tests ───────────────────────────────────────────────────────────

class TestRRFFusion:
    def _make_searcher(self, nodes):
        config = MagicMock()
        config.embedding_model = "text-embedding-3-large"
        client = MagicMock()
        client.embeddings.create.return_value = MagicMock(
            data=[MagicMock(embedding=[0.1, 0.2, 0.3])]
        )
        collections = {"prose": MagicMock()}
        collections["prose"].query.return_value = {"ids": [[]], "distances": [[]]}
        collections["prose"].count.return_value = 10
        searcher = HybridSearcher(config, client, collections, nodes)
        return searcher

    def test_rrf_score_increases_for_nodes_in_both_lists(self):
        nodes = [make_node(f"n{i}", text=f"content {i}") for i in range(5)]
        searcher = self._make_searcher(nodes)
        vector = [("n1", 0), ("n2", 1)]
        bm25 = [("n1", 0), ("n3", 1)]
        fused = searcher._rrf_merge(vector, bm25)
        # n1 appears in both — should have highest score
        top = fused[0]
        assert top[0] == "n1"

    def test_rrf_merge_deduplicates_nodes(self):
        nodes = [make_node("n1")]
        searcher = self._make_searcher(nodes)
        vector = [("n1", 0), ("n2", 1)]
        bm25 = [("n1", 0), ("n2", 1)]
        fused = searcher._rrf_merge(vector, bm25)
        ids = [r[0] for r in fused]
        assert ids.count("n1") == 1

    def test_empty_inputs_return_empty(self):
        nodes = []
        searcher = self._make_searcher(nodes)
        fused = searcher._rrf_merge([], [])
        assert fused == []


# ── reranker.py tests ─────────────────────────────────────────────────────────

class TestCohereReranker:
    def test_rerank_returns_sorted_by_score(self, mock_config):
        mock_cohere = MagicMock()
        mock_cohere.rerank.return_value = MagicMock(
            results=[
                MagicMock(index=1, relevance_score=0.9),
                MagicMock(index=0, relevance_score=0.4),
            ]
        )
        reranker = CohereReranker(mock_config)
        reranker.client = mock_cohere
        candidates = [("n1", "text one"), ("n2", "text two")]
        results = reranker.rerank("query", candidates, top_n=2)
        assert results[0][1] > results[1][1]

    def test_rerank_drops_below_threshold(self, mock_config):
        mock_cohere = MagicMock()
        mock_cohere.rerank.return_value = MagicMock(
            results=[
                MagicMock(index=0, relevance_score=0.05),  # below threshold
            ]
        )
        reranker = CohereReranker(mock_config)
        reranker.client = mock_cohere
        results = reranker.rerank("query", [("n1", "text")], top_n=5)
        assert len(results) == 0

    def test_rerank_falls_back_on_api_error(self, mock_config):
        mock_cohere = MagicMock()
        mock_cohere.rerank.side_effect = Exception("API error")
        reranker = CohereReranker(mock_config)
        reranker.client = mock_cohere
        candidates = [("n1", "text one"), ("n2", "text two")]
        results = reranker.rerank("query", candidates, top_n=2)
        assert len(results) == 2  # fallback returns original order


# ── expander.py tests ─────────────────────────────────────────────────────────

class TestParentExpander:
    def test_expands_child_to_parent(self, mock_docstore):
        child = make_node("c1", parent_id="parent-1")
        expander = ParentExpander(mock_docstore)
        chunks = expander.expand(
            reranked_hits=[("c1", 0.8)],
            child_node_map={"c1": child},
            vector_ranks={"c1": 0},
            bm25_ranks={"c1": 1},
            rrf_scores={"c1": 0.05},
            collection_names={"c1": "prose"},
            query_variants_map={"c1": "original"},
        )
        assert len(chunks) == 1
        assert chunks[0].parent_node is not None
        assert chunks[0].cohere_score == 0.8

    def test_deduplicates_shared_parents(self, mock_docstore):
        child1 = make_node("c1", parent_id="parent-1")
        child2 = make_node("c2", parent_id="parent-1")
        expander = ParentExpander(mock_docstore)
        chunks = expander.expand(
            reranked_hits=[("c1", 0.9), ("c2", 0.8)],
            child_node_map={"c1": child1, "c2": child2},
            vector_ranks={"c1": 0, "c2": 1},
            bm25_ranks={"c1": 0, "c2": 1},
            rrf_scores={"c1": 0.05, "c2": 0.04},
            collection_names={"c1": "prose", "c2": "prose"},
            query_variants_map={"c1": "original", "c2": "original"},
        )
        # Both children share parent-1 — should only appear once
        assert len(chunks) == 1

    def test_handles_missing_parent_gracefully(self):
        docstore = MagicMock()
        docstore.get_document.side_effect = Exception("not found")
        child = make_node("c1", parent_id="missing-parent")
        expander = ParentExpander(docstore)
        chunks = expander.expand(
            reranked_hits=[("c1", 0.7)],
            child_node_map={"c1": child},
            vector_ranks={"c1": 0},
            bm25_ranks={},
            rrf_scores={"c1": 0.05},
            collection_names={"c1": "prose"},
            query_variants_map={"c1": "original"},
        )
        # Falls back to child-only chunk
        assert len(chunks) == 1
        assert chunks[0].parent_node is None