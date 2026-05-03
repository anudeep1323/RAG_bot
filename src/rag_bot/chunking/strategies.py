"""
Chunking strategies — one per content type.

Each strategy takes an ExtractedElement and returns a list of child text
chunks (strings) with their metadata. The engine (engine.py) handles
converting these into LlamaIndex nodes with relationships.

Design principle: strategies return plain strings + metadata dicts,
NOT LlamaIndex nodes. This keeps them framework-agnostic and testable.
The engine wraps them into nodes.
"""

from rag_bot.config import ChunkingConfig
from rag_bot.logger import get_logger
from rag_bot.types import ExtractedElement

logger = get_logger(__name__)


# ── Output type from every strategy ──────────────────────────────────────────

class Chunk:
    """
    A single chunk produced by a strategy.

    Lightweight container — the engine converts these into LlamaIndex
    TextNodes with relationships and enriched metadata.
    """

    __slots__ = ("text", "metadata")

    def __init__(self, text: str, metadata: dict | None = None):
        self.text = text
        self.metadata = metadata or {}

    def __repr__(self) -> str:
        preview = self.text[:60] + "..." if len(self.text) > 60 else self.text
        return f"Chunk({len(self.text)} chars: '{preview}')"

    def __len__(self) -> int:
        return len(self.text)


# ═══════════════════════════════════════════════════════════════════════════
# 1. STRUCTURED PROSE (documents with headings)
# ═══════════════════════════════════════════════════════════════════════════
#
# Two-pass hierarchical splitting:
#   Pass 1: Split on markdown headings (preserves section structure)
#   Pass 2: Split oversized sections with RecursiveCharacterTextSplitter
#
# Every chunk inherits the heading hierarchy as metadata so it knows
# which section it belongs to.
# ═══════════════════════════════════════════════════════════════════════════

def chunk_structured_text(element: ExtractedElement, config: ChunkingConfig) -> list[Chunk]:
    """
    Split structured prose (with headings) using hierarchical splitting.

    Pass 1: MarkdownHeaderTextSplitter splits on # headings.
    Pass 2: RecursiveCharacterTextSplitter handles oversized sections.
    """
    from langchain_text_splitters import (
        MarkdownHeaderTextSplitter,
        RecursiveCharacterTextSplitter,
    )

    # Pass 1: Split on heading structure
    headers_to_split = [
        ("#", "heading_1"),
        ("##", "heading_2"),
        ("###", "heading_3"),
        ("####", "heading_4"),
    ]
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split,
        strip_headers=False,  # keep headings in the text for context
    )
    md_docs = md_splitter.split_text(element.content)

    # Pass 2: Split oversized sections further
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.structured_chunk_size,
        chunk_overlap=config.structured_chunk_overlap,
        separators=["\n\n", "\n", ". ", " "],
        length_function=len,
    )

    chunks = []
    for doc in md_docs:
        # Build section hierarchy from markdown splitter metadata
        section_path = []
        for key in ("heading_1", "heading_2", "heading_3", "heading_4"):
            if key in doc.metadata:
                section_path.append(doc.metadata[key])

        section_meta = {
            "section_hierarchy": section_path,
            "section": " > ".join(section_path) if section_path else "",
        }

        # If this section fits in one chunk, keep it whole
        if len(doc.page_content) <= config.structured_chunk_size:
            chunks.append(Chunk(
                text=doc.page_content,
                metadata={**element.metadata, **section_meta},
            ))
        else:
            # Split oversized section
            sub_docs = recursive_splitter.split_text(doc.page_content)
            for j, sub_text in enumerate(sub_docs):
                chunks.append(Chunk(
                    text=sub_text,
                    metadata={
                        **element.metadata,
                        **section_meta,
                        "sub_chunk_index": j,
                    },
                ))

    logger.debug(f"Structured: {len(chunks)} chunks from {element.metadata.get('filename', '?')}")
    return chunks


# ═══════════════════════════════════════════════════════════════════════════
# 2. UNSTRUCTURED PROSE (emails, transcripts, OCR, plain text)
# ═══════════════════════════════════════════════════════════════════════════
#
# Semantic chunking: embed each sentence, split where topic changes.
# Falls back to recursive splitting if embeddings aren't available.
# ═══════════════════════════════════════════════════════════════════════════

def chunk_plain_text(element: ExtractedElement, config: ChunkingConfig) -> list[Chunk]:
    """
    Split plain text using semantic chunking (groups sentences by meaning).

    Falls back to recursive splitting if the semantic splitter fails
    (e.g., no API key, text too short for meaningful embeddings).
    """
    try:
        return _semantic_chunk(element, config)
    except Exception as e:
        logger.warning(f"Semantic chunking failed, falling back to recursive: {e}")
        return _recursive_chunk(element, config)


def _semantic_chunk(element: ExtractedElement, config: ChunkingConfig) -> list[Chunk]:
    """Group sentences by embedding similarity."""
    from llama_index.core.node_parser import SemanticSplitterNodeParser
    from llama_index.core.schema import Document as LIDocument
    from llama_index.embeddings.openai import OpenAIEmbedding

    embed_model = OpenAIEmbedding(model_name=config.semantic_embed_model)
    splitter = SemanticSplitterNodeParser(
        embed_model=embed_model,
        breakpoint_percentile_threshold=config.semantic_breakpoint_percentile,
        buffer_size=config.semantic_buffer_size,
    )

    li_doc = LIDocument(text=element.content, metadata=element.metadata)
    nodes = splitter.get_nodes_from_documents([li_doc])

    chunks = []
    for node in nodes:
        chunks.append(Chunk(
            text=node.get_content(),
            metadata={**element.metadata},
        ))

    logger.debug(f"Semantic: {len(chunks)} chunks from {element.metadata.get('filename', '?')}")
    return chunks


def _recursive_chunk(element: ExtractedElement, config: ChunkingConfig) -> list[Chunk]:
    """Fallback: split on paragraph/sentence boundaries."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.structured_chunk_size,
        chunk_overlap=config.structured_chunk_overlap,
        separators=["\n\n", "\n", ". ", " "],
    )
    texts = splitter.split_text(element.content)

    return [
        Chunk(text=t, metadata={**element.metadata})
        for t in texts
    ]


# ═══════════════════════════════════════════════════════════════════════════
# 3. TABLES (CSV, XLSX, PDF tables, DOCX tables)
# ═══════════════════════════════════════════════════════════════════════════
#
# Tables are already chunked by Element 1 (TabularLoader splits large
# tables into row groups). Here we just wrap them as Chunks and ensure
# each one has its contextual header prepended.
# ═══════════════════════════════════════════════════════════════════════════

def chunk_table(element: ExtractedElement, config: ChunkingConfig) -> list[Chunk]:
    """
    Wrap a table element as a chunk.

    Tables arrive pre-chunked from Element 1 (row groups with headers).
    We just add the contextual prefix and pass through.
    """
    return [Chunk(
        text=element.content,
        metadata={**element.metadata},
    )]


# ═══════════════════════════════════════════════════════════════════════════
# 4. IMAGE DESCRIPTIONS (GPT-4o vision output)
# ═══════════════════════════════════════════════════════════════════════════
#
# Image descriptions are already concise text from GPT-4o.
# Usually under 500 tokens — no splitting needed, just wrap as a chunk.
# ═══════════════════════════════════════════════════════════════════════════

def chunk_image_description(element: ExtractedElement, config: ChunkingConfig) -> list[Chunk]:
    """Wrap image description as a single chunk (already concise from GPT-4o)."""
    return [Chunk(
        text=element.content,
        metadata={**element.metadata},
    )]


# ═══════════════════════════════════════════════════════════════════════════
# 5. SLIDES (PPTX)
# ═══════════════════════════════════════════════════════════════════════════
#
# Each slide is already one element from Element 1 (title + body + notes
# + image descriptions combined). Usually fits in one chunk.
# If a slide is unusually long, fall back to recursive splitting.
# ═══════════════════════════════════════════════════════════════════════════

def chunk_slide(element: ExtractedElement, config: ChunkingConfig) -> list[Chunk]:
    """
    One chunk per slide. Falls back to splitting if a slide is very long.
    """
    if len(element.content) <= config.structured_chunk_size * 2:
        return [Chunk(
            text=element.content,
            metadata={**element.metadata},
        )]
    else:
        # Rare case: very long slide with extensive speaker notes
        return _recursive_chunk(element, config)


# ═══════════════════════════════════════════════════════════════════════════
# 6. CODE (source files)
# ═══════════════════════════════════════════════════════════════════════════
#
# Language-aware splitting: cuts on function/class boundaries, not
# arbitrary character counts. Keeps logical units together.
# ═══════════════════════════════════════════════════════════════════════════

def chunk_code(element: ExtractedElement, config: ChunkingConfig) -> list[Chunk]:
    """
    Split code on function/class boundaries using language-aware splitter.
    """
    from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

    # Map our language names to LangChain's Language enum
    lang_map = {
        "python": Language.PYTHON,
        "javascript": Language.JS,
        "typescript": Language.TS,
        "java": Language.JAVA,
        "go": Language.GO,
        "ruby": Language.RUBY,
        "rust": Language.RUST,
        "c": Language.C,
        "cpp": Language.CPP,
        "html": Language.HTML,
        "markdown": Language.MARKDOWN,
    }

    language = element.metadata.get("language", "unknown")
    lang_enum = lang_map.get(language)

    if lang_enum:
        splitter = RecursiveCharacterTextSplitter.from_language(
            language=lang_enum,
            chunk_size=config.code_chunk_size,
            chunk_overlap=config.code_chunk_overlap,
        )
    else:
        # Unknown language — fall back to generic splitting
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.code_chunk_size,
            chunk_overlap=config.code_chunk_overlap,
            separators=["\n\n", "\n", " "],
        )

    texts = splitter.split_text(element.content)

    return [
        Chunk(text=t, metadata={**element.metadata})
        for t in texts
    ]


# ═══════════════════════════════════════════════════════════════════════════
# 7. SCANNED TEXT (OCR output)
# ═══════════════════════════════════════════════════════════════════════════
#
# OCR text is messy — no reliable paragraph breaks, no headings.
# Same strategy as plain text: semantic chunking with recursive fallback.
# ═══════════════════════════════════════════════════════════════════════════

def chunk_scanned_text(element: ExtractedElement, config: ChunkingConfig) -> list[Chunk]:
    """OCR output → semantic chunking (same as plain text)."""
    return chunk_plain_text(element, config)