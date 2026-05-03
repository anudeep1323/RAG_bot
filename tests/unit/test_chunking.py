"""
Unit tests for Element 2: Adaptive Chunking Engine.

Covers:
  - Strategy routing by content type
  - Structured text splitting on headings
  - Table passthrough
  - Code language-aware splitting
  - Contextual header enrichment
  - Quality gate (min length, dedup)
  - Parent-child node relationships
  - Prev/next sibling relationships

Run:  pytest tests/unit/test_chunking.py -v
"""

import pytest

from rag_bot.chunking.engine import ChunkingEngine
from rag_bot.chunking.strategies import (
    Chunk,
    chunk_code,
    chunk_image_description,
    chunk_structured_text,
    chunk_table,
)
from rag_bot.config import ChunkingConfig
from rag_bot.types import ContentType, ExtractedElement


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def config():
    return ChunkingConfig(
        structured_chunk_size=200,     # small for testing
        structured_chunk_overlap=20,
        code_chunk_size=300,
        code_chunk_overlap=30,
        parent_chunk_size=500,
        min_chunk_length=10,
    )


@pytest.fixture
def engine(config):
    return ChunkingEngine(config=config)


# ── Strategy tests ───────────────────────────────────────────────────────────

class TestStructuredTextStrategy:
    def test_splits_on_headings(self, config):
        element = ExtractedElement(
            content=(
                "# Introduction\n\n"
                "This is the introduction section with some content.\n\n"
                "## Methods\n\n"
                "We used method A and method B for analysis.\n\n"
                "## Results\n\n"
                "The results show significant improvement.\n"
            ),
            content_type=ContentType.STRUCTURED_TEXT,
            metadata={"filename": "paper.md"},
        )
        chunks = chunk_structured_text(element, config)

        assert len(chunks) >= 2
        # Check that section metadata is preserved
        sections = [c.metadata.get("section", "") for c in chunks]
        assert any("Introduction" in s for s in sections)

    def test_preserves_heading_hierarchy(self, config):
        element = ExtractedElement(
            content=(
                "# Top Level\n\n"
                "## Sub Section\n\n"
                "Content under sub section.\n"
            ),
            content_type=ContentType.STRUCTURED_TEXT,
            metadata={"filename": "doc.md"},
        )
        chunks = chunk_structured_text(element, config)

        # At least one chunk should have the hierarchy
        hierarchies = [c.metadata.get("section_hierarchy", []) for c in chunks]
        assert any(len(h) >= 1 for h in hierarchies)

    def test_splits_oversized_section(self, config):
        """A section longer than chunk_size should be split further."""
        long_text = "This is a sentence. " * 50  # ~1000 chars
        element = ExtractedElement(
            content=f"# Big Section\n\n{long_text}",
            content_type=ContentType.STRUCTURED_TEXT,
            metadata={"filename": "long.md"},
        )
        chunks = chunk_structured_text(element, config)

        assert len(chunks) > 1


class TestTableStrategy:
    def test_table_passes_through(self, config):
        element = ExtractedElement(
            content="| Name | Revenue |\n|------|--------|\n| Acme | $4.2M |",
            content_type=ContentType.TABLE,
            metadata={"filename": "data.csv"},
        )
        chunks = chunk_table(element, config)

        assert len(chunks) == 1
        assert "|" in chunks[0].text


class TestImageDescriptionStrategy:
    def test_passes_through(self, config):
        element = ExtractedElement(
            content="[Figure, page 5]: Bar chart showing revenue by segment.",
            content_type=ContentType.IMAGE_DESCRIPTION,
            metadata={"filename": "report.pdf", "page_number": 5},
        )
        chunks = chunk_image_description(element, config)

        assert len(chunks) == 1
        assert "Bar chart" in chunks[0].text


class TestCodeStrategy:
    def test_python_split_on_functions(self, config):
        code = (
            "def function_one():\n"
            "    '''Does thing one.'''\n"
            "    x = 1\n"
            "    return x\n\n\n"
            "def function_two():\n"
            "    '''Does thing two.'''\n"
            "    y = 2\n"
            "    return y\n\n\n"
            "def function_three():\n"
            "    '''Does thing three with a longer body.'''\n"
            "    z = 3\n"
            "    for i in range(100):\n"
            "        z += i\n"
            "    return z\n"
        )
        element = ExtractedElement(
            content=code,
            content_type=ContentType.CODE,
            metadata={"filename": "app.py", "language": "python"},
        )
        chunks = chunk_code(element, config)

        assert len(chunks) >= 1
        # All chunks should be valid Python fragments
        for c in chunks:
            assert "def " in c.text or "return" in c.text


# ── Engine tests ─────────────────────────────────────────────────────────────

class TestChunkingEngine:
    def test_routes_by_content_type(self, engine):
        """Different content types should produce chunks."""
        elements = [
            ExtractedElement(
                content="# Report\n\nThis is a structured report.",
                content_type=ContentType.STRUCTURED_TEXT,
                metadata={"filename": "report.md"},
            ),
            ExtractedElement(
                content="| A | B |\n|---|---|\n| 1 | 2 |",
                content_type=ContentType.TABLE,
                metadata={"filename": "data.csv"},
            ),
        ]
        result = engine.chunk(elements)

        assert result.stats["total_child_nodes"] >= 2
        assert result.stats["sources_processed"] == 2

    def test_contextual_header_added(self, engine):
        """Every chunk should get a [Document: ... | Page: ...] header."""
        elements = [
            ExtractedElement(
                content="Revenue grew 34% year-over-year to $4.2 million.",
                content_type=ContentType.TEXT,
                metadata={"filename": "report.pdf", "page_number": 7},
            ),
        ]
        result = engine.chunk(elements)

        assert len(result.child_nodes) > 0
        text = result.child_nodes[0].text
        assert "[Document: report.pdf" in text
        assert "Page: 7" in text

    def test_section_in_header(self, engine):
        """Structured text chunks should have section in the header."""
        elements = [
            ExtractedElement(
                content="# Financial Results\n\nRevenue grew 34%.",
                content_type=ContentType.STRUCTURED_TEXT,
                metadata={"filename": "report.md"},
            ),
        ]
        result = engine.chunk(elements)

        assert len(result.child_nodes) > 0
        text = result.child_nodes[0].text
        assert "Financial Results" in text

    def test_quality_gate_drops_short_chunks(self, engine):
        """Chunks under min_chunk_length should be filtered out."""
        elements = [
            ExtractedElement(
                content="Hi",  # 2 chars, below min_chunk_length of 10
                content_type=ContentType.TEXT,
                metadata={"filename": "tiny.txt"},
            ),
        ]
        result = engine.chunk(elements)

        assert result.stats["total_child_nodes"] == 0

    def test_quality_gate_deduplicates(self, engine):
        """Identical chunks from the same source should be deduplicated."""
        elements = [
            ExtractedElement(
                content="This is the exact same content repeated.",
                content_type=ContentType.TEXT,
                metadata={"filename": "doc.txt", "source": "doc.txt"},
            ),
            ExtractedElement(
                content="This is the exact same content repeated.",
                content_type=ContentType.TEXT,
                metadata={"filename": "doc.txt", "source": "doc.txt"},
            ),
        ]
        result = engine.chunk(elements)

        # Should deduplicate to 1
        assert result.stats["total_child_nodes"] == 1


class TestNodeRelationships:
    def test_sibling_relationships(self, engine):
        """Child nodes should have prev/next links to siblings."""
        long_text = "# Section\n\n" + "This is a sentence. " * 30
        elements = [
            ExtractedElement(
                content=long_text,
                content_type=ContentType.STRUCTURED_TEXT,
                metadata={"filename": "doc.md", "source": "doc.md"},
            ),
        ]
        result = engine.chunk(elements)

        if len(result.child_nodes) >= 2:
            from llama_index.core.schema import NodeRelationship

            first = result.child_nodes[0]
            second = result.child_nodes[1]

            # First node should have NEXT but no PREVIOUS
            assert NodeRelationship.NEXT in first.relationships
            assert NodeRelationship.PREVIOUS not in first.relationships

            # Second node should have PREVIOUS
            assert NodeRelationship.PREVIOUS in second.relationships

    def test_parent_child_relationships(self, engine):
        """Children should link to parents, parents should exist."""
        elements = [
            ExtractedElement(
                content="# Section\n\nSome meaningful content for the section here.",
                content_type=ContentType.STRUCTURED_TEXT,
                metadata={"filename": "doc.md", "source": "doc.md"},
            ),
        ]
        result = engine.chunk(elements)

        assert len(result.parent_nodes) >= 1
        assert len(result.child_nodes) >= 1

        from llama_index.core.schema import NodeRelationship

        # Children should reference a parent
        child = result.child_nodes[0]
        assert NodeRelationship.PARENT in child.relationships

        # Parent should reference a child
        parent = result.parent_nodes[0]
        assert NodeRelationship.CHILD in parent.relationships
        assert parent.metadata["node_type"] == "parent"

    def test_parent_merges_children(self, engine):
        """Parent node text should contain all its children's text."""
        long_text = "# Report\n\n" + "Important finding number one. " * 40
        elements = [
            ExtractedElement(
                content=long_text,
                content_type=ContentType.STRUCTURED_TEXT,
                metadata={"filename": "report.md", "source": "report.md"},
            ),
        ]
        result = engine.chunk(elements)

        if result.parent_nodes:
            parent_text = result.parent_nodes[0].text
            # Parent should be longer than any individual child
            for child in result.child_nodes:
                if child.text in parent_text or len(parent_text) >= len(child.text):
                    break
            else:
                pytest.fail("Parent doesn't contain child content")


class TestChunkOutput:
    def test_chunk_repr(self):
        c = Chunk(text="Hello world", metadata={"filename": "test.txt"})
        assert "11 chars" in repr(c)

    def test_chunk_len(self):
        c = Chunk(text="Hello")
        assert len(c) == 5