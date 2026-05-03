"""
Central configuration.

Loads secrets from .env, exposes all tunable parameters as typed dataclasses.
Every element imports its settings from here — single source of truth.

Usage:
    from rag_bot.config import get_config
    config = get_config()
    print(config.openai_api_key)
    print(config.ingestion.vision_model)
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root (walks up from this file's location)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(_PROJECT_ROOT / ".env")


# ==========================================================================
# Per-element configs
# ==========================================================================

@dataclass(frozen=True)
class IngestionConfig:
    """Element 1: Document ingestion settings."""

    # OCR
    ocr_enabled: bool = True
    ocr_min_text_length: int = 50

    # Vision (GPT-4o for image/chart description)
    vision_model: str = "gpt-4o-mini"
    vision_max_tokens: int = 500
    vision_prompt: str = (
        "You are analyzing a figure from a document. Extract ALL information:\n"
        "1. Chart/image type (bar, line, pie, diagram, photo, table, etc.)\n"
        "2. Title and axis labels if present\n"
        "3. Every data point with exact values (read numbers carefully)\n"
        "4. Trends: what's going up, down, or staying flat\n"
        "5. Key takeaway: the one thing this figure is trying to show\n\n"
        "Format as structured text. Be precise with numbers."
    )

    # Content detection thresholds (for PDF page analysis)
    heading_size_ratio: float = 1.3  # font > median * this = heading

    # Table handling
    table_max_rows_whole: int = 30
    table_rows_per_chunk: int = 25
    table_overlap_rows: int = 3

    # Minimum image size in bytes to send to vision (skip tiny icons)
    min_image_bytes: int = 5000

    # Mixed-layout parser: "unstructured", "llamaparse", "auto"
    mixed_layout_parser: str = "unstructured"


@dataclass(frozen=True)
class ChunkingConfig:
    """Element 2: Chunking parameters."""

    # Structured prose (documents with headings)
    structured_chunk_size: int = 512
    structured_chunk_overlap: int = 50

    # Semantic chunking (flat text, emails, OCR)
    semantic_breakpoint_percentile: int = 95
    semantic_buffer_size: int = 1
    semantic_embed_model: str = "text-embedding-3-small"

    # Code
    code_chunk_size: int = 1000
    code_chunk_overlap: int = 100

    # Parent chunk size (for small-to-big retrieval)
    parent_chunk_size: int = 2048
    parent_chunk_overlap: int = 200

    # Quality gate
    min_chunk_length: int = 50
    dedup_similarity_threshold: float = 0.95


@dataclass(frozen=True)
class EmbeddingConfig:
    """Element 3: Embedding + vector store settings."""

    model: str = "text-embedding-3-large"
    dimensions: int = 3072
    vector_store_path: str = "./data/processed/chroma_db"


@dataclass(frozen=True)
class RetrievalConfig:
    """Element 4: Retrieval settings."""

    vector_top_k: int = 20
    bm25_top_k: int = 20
    rerank_top_k: int = 5
    multi_query_count: int = 3


@dataclass(frozen=True)
class GenerationConfig:
    """Element 5: LLM generation settings."""

    model: str = "gpt-4o"
    fallback_model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_tokens: int = 1500
    system_prompt: str = (
        "You are a helpful assistant that answers questions based ONLY on the "
        "provided context. Follow these rules:\n"
        "1. Only use information from the provided context to answer.\n"
        "2. Cite your sources using [Doc: filename, Page: N] format.\n"
        "3. If the context doesn't contain enough information, say so clearly.\n"
        "4. Never make up information not present in the context.\n"
        "5. For numerical data, quote exact figures from the context."
    )


# ==========================================================================
# Master config
# ==========================================================================

@dataclass
class RAGConfig:
    """
    Master configuration. Single source of truth for the entire system.

    Loads API keys from environment variables (.env file).
    All tunable parameters have sensible defaults that can be overridden.
    """

    ingestion: IngestionConfig = field(default_factory=IngestionConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)

    # Logging
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    # ── API keys from .env ───────────────────────────────────────────────

    @property
    def openai_api_key(self) -> str:
        key = os.getenv("OPENAI_API_KEY", "")
        if not key:
            raise ValueError(
                "OPENAI_API_KEY not set. "
                "Copy .env.example to .env and add your key."
            )
        return key

    @property
    def llama_cloud_api_key(self) -> str:
        """Optional — only needed if using LlamaParse."""
        return os.getenv("LLAMA_CLOUD_API_KEY", "")

    @property
    def cohere_api_key(self) -> str:
        """Optional — only needed if using Cohere reranker."""
        return os.getenv("COHERE_API_KEY", "")


# ==========================================================================
# Singleton accessor
# ==========================================================================

_config: RAGConfig | None = None


def get_config() -> RAGConfig:
    """Get the global config instance (created once, reused everywhere)."""
    global _config
    if _config is None:
        _config = RAGConfig()
    return _config
