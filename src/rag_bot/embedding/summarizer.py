"""
Document-level summary generation for Tier 3 of the three-tier architecture.

For each unique document in the chunked nodes, we generate a single high-level
summary using GPT-4o. This summary is:
  - Embedded and stored in the 'summaries' Chroma collection
  - Linked to all parent nodes belonging to that document via metadata
  - Used at retrieval time for broad/high-level queries that no single child
    chunk would answer well (e.g. "what does this contract say about termination?")

Cost note: we sample up to MAX_SAMPLE_CHARS chars from the document to avoid
sending enormous prompts. For very large docs, we use the first N parent nodes.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple

from llama_index.core.schema import TextNode, NodeRelationship, RelatedNodeInfo
from openai import OpenAI

from rag_bot.config import EmbeddingConfig
from rag_bot.logger import get_logger

logger = get_logger(__name__)

# Characters sampled from a document to feed into summary prompt.
# ~6000 chars ≈ ~1500 tokens — keeps cost predictable.
MAX_SAMPLE_CHARS = 6_000

SUMMARY_SYSTEM_PROMPT = """You are a precise document analyst.
Your task is to produce a dense, factual summary of the document provided.
The summary will be used as a search index entry, so it must:
- Cover the document's main topics, entities, and key facts
- Be written in plain prose (no bullet points)
- Be between 150-250 words
- Not include phrases like "this document" or "the text discusses"
Respond with the summary only."""


def group_nodes_by_document(nodes: List[TextNode]) -> Dict[str, List[TextNode]]:
    """
    Group parent nodes by their source document.
    Uses metadata['file_name'] or metadata['source'] as the document key.
    """
    groups: Dict[str, List[TextNode]] = {}
    for node in nodes:
        doc_key = (
            node.metadata.get("file_name")
            or node.metadata.get("source")
            or "unknown_document"
        )
        groups.setdefault(doc_key, []).append(node)
    return groups


def sample_document_content(nodes: List[TextNode], max_chars: int = MAX_SAMPLE_CHARS) -> str:
    """
    Build a representative text sample from a document's parent nodes.
    Takes content from nodes in order until max_chars is reached.
    """
    parts = []
    total = 0
    for node in nodes:
        content = node.get_content()
        remaining = max_chars - total
        if remaining <= 0:
            break
        parts.append(content[:remaining])
        total += len(content)
    return "\n\n".join(parts)


class DocumentSummarizer:
    """
    Generates document-level summary TextNodes using GPT-4o.

    Each summary node:
    - Has its own node_id (doc_key + '_summary')
    - Carries metadata linking it to the document (file_name, doc_node_ids)
    - Will be embedded into the 'summaries' Chroma collection
    - Has NodeRelationship.SOURCE pointing to all parent nodes of the document
    """

    def __init__(self, config: EmbeddingConfig, client: OpenAI) -> None:
        self.config = config
        self.client = client
        self.generation_model = "gpt-4o"

    def generate_summaries(
        self,
        parent_nodes: List[TextNode],
    ) -> Tuple[List[TextNode], int]:
        """
        Generate one summary TextNode per unique document.

        Returns:
            summary_nodes: list of TextNode (one per document)
            total_tokens: total tokens consumed across all summary generations
        """
        doc_groups = group_nodes_by_document(parent_nodes)
        summary_nodes: List[TextNode] = []
        total_tokens = 0

        for doc_key, nodes in doc_groups.items():
            logger.info(f"Generating summary for document: {doc_key} ({len(nodes)} parent nodes)")

            sample = sample_document_content(nodes)
            summary_text, tokens_used = self._call_gpt4o(sample, doc_key)
            total_tokens += tokens_used

            summary_node = self._build_summary_node(
                doc_key=doc_key,
                summary_text=summary_text,
                source_nodes=nodes,
            )
            summary_nodes.append(summary_node)
            logger.debug(f"Summary generated for {doc_key}: {len(summary_text)} chars, {tokens_used} tokens")

        return summary_nodes, total_tokens

    def _call_gpt4o(self, document_sample: str, doc_key: str) -> Tuple[str, int]:
        """
        Call GPT-4o to generate a summary for a document sample.
        Returns (summary_text, tokens_used).
        """
        try:
            response = self.client.chat.completions.create(
                model=self.generation_model,
                messages=[
                    {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
                    {"role": "user", "content": document_sample},
                ],
                temperature=0.1,  # low temp for factual, consistent summaries
                max_tokens=400,
            )
            summary = response.choices[0].message.content.strip()
            tokens = response.usage.total_tokens
            return summary, tokens

        except Exception as e:
            logger.error(f"Summary generation failed for {doc_key}: {e}")
            # Fallback: use first 300 chars of sample as a degraded summary
            fallback = document_sample[:300] + "..."
            return fallback, 0

    def _build_summary_node(
        self,
        doc_key: str,
        summary_text: str,
        source_nodes: List[TextNode],
    ) -> TextNode:
        """
        Build a TextNode for the document summary.
        Linked to source parent nodes via NodeRelationship.SOURCE.
        """
        node_id = f"{doc_key}__summary"
        parent_node_ids = [n.node_id for n in source_nodes]

        metadata = {
            "file_name": doc_key,
            "node_type": "document_summary",
            "source_node_count": len(source_nodes),
            "parent_node_ids": str(parent_node_ids),  # serialized for Chroma compat
            "content_type": "summary",
        }

        # Build relationships: summary → each parent node as a SOURCE relationship
        relationships = {
            NodeRelationship.SOURCE: RelatedNodeInfo(
                node_id=source_nodes[0].node_id if source_nodes else "",
                metadata={"doc_key": doc_key},
            )
        }

        return TextNode(
            text=summary_text,
            id_=node_id,
            metadata=metadata,
            relationships=relationships,
        )