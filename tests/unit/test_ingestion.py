"""
Unit tests for Element 1: Document Ingestion.

Covers:
  - Content type detection (structured vs unstructured text)
  - Each loader producing correct ExtractedElement types
  - Edge cases (empty files, encoding issues)

Run:  pytest tests/unit/test_ingestion.py -v
"""

import os
import tempfile
from pathlib import Path

import pytest

from rag_bot.config import IngestionConfig
from rag_bot.ingestion import DocumentIngester
from rag_bot.types import ContentType, ExtractedElement


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def config():
    """Config with OCR and vision disabled (no external deps needed)."""
    return IngestionConfig(
        ocr_enabled=False,
        min_image_bytes=999_999_999,  # effectively disables vision
    )


@pytest.fixture
def ingester(config):
    return DocumentIngester(config=config)


@pytest.fixture
def tmp_dir():
    """Temporary directory cleaned up after each test."""
    d = tempfile.mkdtemp(prefix="rag_test_")
    yield d
    import shutil
    shutil.rmtree(d)


def _write(tmp_dir: str, name: str, content: str) -> str:
    """Helper: write a file and return its path."""
    path = os.path.join(tmp_dir, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path


# ── Text loader tests ────────────────────────────────────────────────────────

class TestTextLoader:
    def test_structured_markdown_detected(self, ingester, tmp_dir):
        """Markdown with # headings should be detected as STRUCTURED_TEXT."""
        path = _write(tmp_dir, "report.md", (
            "# Quarterly Report\n\n"
            "## Revenue\n\n"
            "Revenue grew 34% year-over-year.\n\n"
            "## Expenses\n\n"
            "Expenses were flat.\n"
        ))
        elements = ingester.ingest(path)

        assert len(elements) == 1
        assert elements[0].content_type == ContentType.STRUCTURED_TEXT
        assert elements[0].metadata["has_headings"] is True

    def test_plain_text_detected(self, ingester, tmp_dir):
        """Plain text without headings should be detected as TEXT."""
        path = _write(tmp_dir, "email.txt", (
            "Hi team,\n\n"
            "Quick update on the project. We finished the backend work\n"
            "and are now moving into testing.\n\n"
            "Best,\nSarah\n"
        ))
        elements = ingester.ingest(path)

        assert len(elements) == 1
        assert elements[0].content_type == ContentType.TEXT
        assert elements[0].metadata["has_headings"] is False

    def test_empty_file_returns_nothing(self, ingester, tmp_dir):
        """Empty files should produce zero elements."""
        path = _write(tmp_dir, "empty.txt", "")
        elements = ingester.ingest(path)
        assert len(elements) == 0

    def test_whitespace_only_returns_nothing(self, ingester, tmp_dir):
        path = _write(tmp_dir, "spaces.txt", "   \n\n   \n")
        elements = ingester.ingest(path)
        assert len(elements) == 0

    def test_metadata_populated(self, ingester, tmp_dir):
        """Every element should have source metadata."""
        path = _write(tmp_dir, "doc.txt", "Some content here.")
        elements = ingester.ingest(path)

        meta = elements[0].metadata
        assert meta["filename"] == "doc.txt"
        assert meta["source"] == path
        assert "file_type" in meta


# ── CSV loader tests ─────────────────────────────────────────────────────────

class TestTabularLoader:
    def test_csv_produces_summary_and_table(self, ingester, tmp_dir):
        """CSV should produce a summary doc + table chunk(s)."""
        path = _write(tmp_dir, "data.csv", (
            "Name,Revenue,Growth\n"
            "Enterprise,2800000,0.47\n"
            "Consumer,1100000,-0.12\n"
        ))
        elements = ingester.ingest(path)

        # Should have at least 2: summary + table
        assert len(elements) >= 2

        types = [e.content_type for e in elements]
        assert all(t == ContentType.TABLE for t in types)

        # Summary should describe the dataset
        summary = elements[0]
        assert "Columns:" in summary.content
        assert "Revenue" in summary.content

        # Table chunk should be markdown
        table = elements[1]
        assert "|" in table.content
        assert "Enterprise" in table.content

    def test_small_csv_stays_whole(self, ingester, tmp_dir):
        """CSVs under 30 rows should stay as one table chunk."""
        rows = "id,value\n" + "\n".join(f"{i},{i*10}" for i in range(10))
        path = _write(tmp_dir, "small.csv", rows)
        elements = ingester.ingest(path)

        # summary + 1 whole table = 2 elements
        assert len(elements) == 2

    def test_large_csv_gets_chunked(self, tmp_dir):
        """CSVs over max_rows_whole should be split into row groups."""
        config = IngestionConfig(
            ocr_enabled=False,
            min_image_bytes=999_999_999,
            table_max_rows_whole=10,
            table_rows_per_chunk=5,
            table_overlap_rows=1,
        )
        ingester = DocumentIngester(config=config)

        rows = "id,value\n" + "\n".join(f"{i},{i*10}" for i in range(25))
        path = _write(tmp_dir, "big.csv", rows)
        elements = ingester.ingest(path)

        # summary + multiple chunks
        assert len(elements) > 3
        # Each table chunk should have markdown pipe characters
        for e in elements[1:]:
            assert "|" in e.content


# ── Code loader tests ────────────────────────────────────────────────────────

class TestCodeLoader:
    def test_python_detected(self, ingester, tmp_dir):
        path = _write(tmp_dir, "app.py", (
            "def main():\n"
            "    print('hello world')\n"
        ))
        elements = ingester.ingest(path)

        assert len(elements) == 1
        assert elements[0].content_type == ContentType.CODE
        assert elements[0].metadata["language"] == "python"

    def test_javascript_detected(self, ingester, tmp_dir):
        path = _write(tmp_dir, "index.js", "const x = 42;\nconsole.log(x);\n")
        elements = ingester.ingest(path)

        assert elements[0].metadata["language"] == "javascript"


# ── Directory ingestion tests ────────────────────────────────────────────────

class TestDirectoryIngestion:
    def test_ingests_multiple_files(self, ingester, tmp_dir):
        _write(tmp_dir, "a.txt", "Hello world")
        _write(tmp_dir, "b.md", "# Title\n\nContent here")
        _write(tmp_dir, "c.csv", "x,y\n1,2\n3,4\n")

        elements = ingester.ingest_directory(tmp_dir)

        filenames = {e.metadata["filename"] for e in elements}
        assert "a.txt" in filenames
        assert "b.md" in filenames
        assert "c.csv" in filenames

    def test_skips_unsupported_extensions(self, ingester, tmp_dir):
        _write(tmp_dir, "good.txt", "Hello")
        _write(tmp_dir, "bad.xyz", "This should be skipped")

        elements = ingester.ingest_directory(tmp_dir)
        filenames = {e.metadata["filename"] for e in elements}
        assert "good.txt" in filenames
        assert "bad.xyz" not in filenames

    def test_unsupported_file_raises(self, ingester, tmp_dir):
        path = _write(tmp_dir, "file.xyz", "content")
        with pytest.raises(ValueError, match="Unsupported"):
            ingester.ingest(path)


# ── ExtractedElement tests ───────────────────────────────────────────────────

class TestExtractedElement:
    def test_repr(self):
        e = ExtractedElement(
            content="Revenue grew 34% year-over-year.",
            content_type=ContentType.TEXT,
            metadata={"filename": "report.pdf"},
        )
        r = repr(e)
        assert "text" in r
        assert "report.pdf" in r

    def test_len(self):
        e = ExtractedElement(content="hello", content_type=ContentType.TEXT)
        assert len(e) == 5
