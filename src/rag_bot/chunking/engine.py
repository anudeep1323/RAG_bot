"""
Chunking Engine — the orchestrator for Element 2.

Responsibilities:
  1. Route each ExtractedElement to the right chunking strategy
  2. Prepend contextual headers to every chunk
  3. Build parent nodes (for small-to-big retrieval)
  4. Create LlamaIndex TextNodes with prev/next/parent relationships
  5. Run the quality gate (min length, dedup, cleanup)

Usage:
    from rag_bot.chunking import ChunkingEngine
    engine = ChunkingEngine()
    result = engine.chunk(elements)  # returns ChunkingResult
    print(result.child_nodes)   # for vector indexing
    print(result.parent_nodes)  # for docstore
"""

import hashlib
from dataclasses import dataclass, field

from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode

from rag_bot.chunking.strategies import (
    Chunk,
    chunk_code,
    chunk_image_description,
    chunk_plain_text,
    chunk_scanned_text,
    chunk_slide,
    chunk_structured_text,
    chunk_table,
)
from rag_bot.config import ChunkingConfig, get_config
from rag_bot.logger import get_logger
from rag_bot.types import ContentType, ExtractedElement

logger = get_logger(__name__)


# ── Output ───────────────────────────────────────────────────────────────────

@dataclass
class ChunkingResult:
    """
    Output of the chunking engine.

    child_nodes:  Small chunks for vector indexing (search targets).
    parent_nodes: Large composite chunks for LLM context (stored in docstore).
    stats:        Summary of what was processed.
    """

    child_nodes: list[TextNode] = field(default_factory=list)
    parent_nodes: list[TextNode] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


# ── Strategy routing table ───────────────────────────────────────────────────

STRATEGY_MAP = {
    ContentType.STRUCTURED_TEXT: chunk_structured_text,
    ContentType.TEXT: chunk_plain_text,
    ContentType.TABLE: chunk_table,
    ContentType.IMAGE_DESCRIPTION: chunk_image_description,
    ContentType.SLIDE: chunk_slide,
    ContentType.CODE: chunk_code,
    ContentType.SCANNED_TEXT: chunk_scanned_text,
}


# ═══════════════════════════════════════════════════════════════════════════
# CHUNKING ENGINE
# ═══════════════════════════════════════════════════════════════════════════

class ChunkingEngine:
    """
    Adaptive chunking engine.

    Takes ExtractedElements from Element 1, routes each to the right
    strategy, enriches chunks with context, and builds LlamaIndex nodes
    with parent-child relationships for small-to-big retrieval.
    """

    def __init__(self, config: ChunkingConfig | None = None):
        self.config = config or get_config().chunking

    def chunk(self, elements: list[ExtractedElement]) -> ChunkingResult:
        """
        Process a list of ExtractedElements into indexed nodes.

        Returns:
            ChunkingResult with child_nodes (for vector store) and
            parent_nodes (for docstore).
        """
        result = ChunkingResult()
        stats: dict[str, int] = {}

        # ── Group elements by source document for composite parents ──
        by_source = self._group_by_source(elements)

        for source, source_elements in by_source.items():
            # Step 1: Chunk each element with its strategy
            all_chunks: list[Chunk] = []
            for elem in source_elements:
                strategy = STRATEGY_MAP.get(elem.content_type)
                if strategy is None:
                    logger.warning(f"No strategy for {elem.content_type}, skipping")
                    continue

                chunks = strategy(elem, self.config)
                all_chunks.extend(chunks)

                # Track stats
                ctype = elem.content_type.value
                stats[ctype] = stats.get(ctype, 0) + len(chunks)

            # Step 2: Quality gate
            all_chunks = self._quality_gate(all_chunks)

            # Step 3: Enrich with contextual headers
            all_chunks = [self._enrich_chunk(c) for c in all_chunks]

            # Step 4: Build parent + child nodes with relationships
            child_nodes, parent_nodes = self._build_nodes(all_chunks, source)

            result.child_nodes.extend(child_nodes)
            result.parent_nodes.extend(parent_nodes)

        result.stats = {
            "total_child_nodes": len(result.child_nodes),
            "total_parent_nodes": len(result.parent_nodes),
            "chunks_by_type": stats,
            "sources_processed": len(by_source),
        }

        logger.info(
            f"Chunking complete: {result.stats['total_child_nodes']} child nodes, "
            f"{result.stats['total_parent_nodes']} parent nodes "
            f"from {result.stats['sources_processed']} sources"
        )
        return result

    # ── Internal methods ─────────────────────────────────────────────────

    def _group_by_source(
        self, elements: list[ExtractedElement]
    ) -> dict[str, list[ExtractedElement]]:
        """Group elements by source file for composite parent creation."""
        groups: dict[str, list[ExtractedElement]] = {}
        for elem in elements:
            key = elem.metadata.get("source", elem.metadata.get("filename", "unknown"))
            groups.setdefault(key, []).append(elem)
        return groups

    def _enrich_chunk(self, chunk: Chunk) -> Chunk:
        """
        Prepend a contextual header so the chunk is self-contained.

        A chunk that says "Revenue grew 34%" is useless without knowing
        whose revenue, which quarter, from which document. The header
        provides that context.
        """
        parts = []
        filename = chunk.metadata.get("filename", "")
        if filename:
            parts.append(f"Document: {filename}")

        section = chunk.metadata.get("section", "")
        if section:
            parts.append(f"Section: {section}")

        page = chunk.metadata.get("page_number")
        if page:
            parts.append(f"Page: {page}")

        slide = chunk.metadata.get("slide_number")
        if slide:
            title = chunk.metadata.get("slide_title", "")
            label = f"Slide: {slide}"
            if title:
                label += f" — {title}"
            parts.append(label)

        row_range = chunk.metadata.get("row_range")
        if row_range:
            parts.append(f"Rows: {row_range}")

        if parts:
            header = "[" + " | ".join(parts) + "]\n\n"
            chunk.text = header + chunk.text

        return chunk

    def _quality_gate(self, chunks: list[Chunk]) -> list[Chunk]:
        """
        Filter out garbage before indexing.

        Removes:
        - Chunks shorter than min_chunk_length
        - Whitespace-only chunks
        - Near-duplicate chunks (by content hash)
        """
        min_len = self.config.min_chunk_length
        seen_hashes: set[str] = set()
        passed: list[Chunk] = []

        for chunk in chunks:
            text = chunk.text.strip()

            # Skip empty / too short
            if len(text) < min_len:
                continue

            # Skip near-duplicates (exact match via hash)
            content_hash = hashlib.md5(text.encode()).hexdigest()
            if content_hash in seen_hashes:
                continue
            seen_hashes.add(content_hash)

            # Normalize whitespace
            chunk.text = " ".join(text.split())
            passed.append(chunk)

        dropped = len(chunks) - len(passed)
        if dropped > 0:
            logger.debug(f"Quality gate: dropped {dropped}/{len(chunks)} chunks")

        return passed

    def _build_nodes(
        self, chunks: list[Chunk], source: str
    ) -> tuple[list[TextNode], list[TextNode]]:
        """
        Convert Chunks into LlamaIndex TextNodes with relationships.

        Creates two levels:
        - Child nodes: individual chunks (go into vector store for search)
        - Parent nodes: groups of consecutive chunks merged together
          (go into docstore for LLM context — small-to-big retrieval)

        Also sets prev/next sibling relationships on child nodes.
        """
        if not chunks:
            return [], []

        # ── Create child nodes ───────────────────────────────────────
        child_nodes: list[TextNode] = []
        for i, chunk in enumerate(chunks):
            node = TextNode(
                text=chunk.text,
                metadata={
                    **chunk.metadata,
                    "chunk_index": i,
                    "node_type": "child",
                },
                excluded_embed_metadata_keys=["chunk_index", "node_type", "source"],
                excluded_llm_metadata_keys=["chunk_index", "node_type", "source"],
            )
            child_nodes.append(node)

        # ── Set prev/next sibling relationships ──────────────────────
        for i in range(len(child_nodes)):
            if i > 0:
                child_nodes[i].relationships[NodeRelationship.PREVIOUS] = (
                    RelatedNodeInfo(node_id=child_nodes[i - 1].node_id)
                )
            if i < len(child_nodes) - 1:
                child_nodes[i].relationships[NodeRelationship.NEXT] = (
                    RelatedNodeInfo(node_id=child_nodes[i + 1].node_id)
                )

        # ── Create parent nodes (groups of children) ────────────────
        parent_nodes: list[TextNode] = []
        parent_size = self.config.parent_chunk_size
        current_parent_texts: list[str] = []
        current_parent_children: list[TextNode] = []
        current_length = 0

        for child in child_nodes:
            child_len = len(child.text)

            # If adding this child would exceed parent size, flush
            if current_length + child_len > parent_size and current_parent_texts:
                parent = self._create_parent_node(
                    current_parent_texts, current_parent_children, source
                )
                parent_nodes.append(parent)
                current_parent_texts = []
                current_parent_children = []
                current_length = 0

            current_parent_texts.append(child.text)
            current_parent_children.append(child)
            current_length += child_len

        # Flush remaining
        if current_parent_texts:
            parent = self._create_parent_node(
                current_parent_texts, current_parent_children, source
            )
            parent_nodes.append(parent)

        return child_nodes, parent_nodes

    def _create_parent_node(
        self,
        texts: list[str],
        children: list[TextNode],
        source: str,
    ) -> TextNode:
        """
        Create a parent node and link its children to it.

        The parent contains the merged text of all its children.
        Each child gets a PARENT relationship pointing to this parent.
        """
        parent = TextNode(
            text="\n\n".join(texts),
            metadata={
                "source": source,
                "node_type": "parent",
                "child_count": len(children),
                "filename": children[0].metadata.get("filename", ""),
            },
            excluded_embed_metadata_keys=["node_type", "child_count", "source"],
            excluded_llm_metadata_keys=["node_type", "child_count", "source"],
        )

        # Link children → parent
        for child in children:
            child.relationships[NodeRelationship.PARENT] = (
                RelatedNodeInfo(node_id=parent.node_id)
            )

        # Link parent → children
        parent.relationships[NodeRelationship.CHILD] = (
            RelatedNodeInfo(node_id=children[0].node_id)
        )

        return parent