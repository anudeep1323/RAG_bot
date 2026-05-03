"""
End-to-end smoke test — Elements 1 through 4.

Runs a real document through the full pipeline:
    Element 1: Ingest PDF → ExtractedElements
    Element 2: Chunk → child + parent TextNodes
    Element 3: Embed → Chroma + SimpleDocumentStore + summaries
    Element 4: Retrieve → hybrid search + rerank + parent expansion

Usage:
    python scripts/smoke_test.py --pdf path/to/doc.pdf --query "your question"

Requires .env with OPENAI_API_KEY and COHERE_API_KEY.
"""

import argparse
import sys
import time
from pathlib import Path

# Ensure src is on the path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dotenv import load_dotenv
load_dotenv()

from rag_bot.config import get_config
from rag_bot.logger import get_logger

logger = get_logger("smoke_test")


def run(pdf_path: str, query: str, persist_dir: str = "data/smoke_test_chroma") -> None:
    print("\n" + "═" * 60)
    print("  RAG Bot — End-to-End Smoke Test")
    print("═" * 60)

    config = get_config()
    total_start = time.time()

    # ── Element 1: Ingestion ──────────────────────────────────────────────────
    print(f"\n[1/4] Ingesting: {pdf_path}")
    from rag_bot.ingestion import DocumentIngester

    ingester = DocumentIngester(config=config.ingestion)
    elements = ingester.ingest(pdf_path)

    print(f"      ✓ Extracted {len(elements)} elements")
    type_counts = {}
    for el in elements:
        type_counts[el.content_type.value] = type_counts.get(el.content_type.value, 0) + 1
    for ctype, count in type_counts.items():
        print(f"        • {ctype}: {count}")

    # ── Element 2: Chunking ───────────────────────────────────────────────────
    print(f"\n[2/4] Chunking {len(elements)} elements...")
    from rag_bot.chunking import ChunkingEngine

    chunker = ChunkingEngine(config=config.chunking)
    chunking_result = chunker.chunk(elements)

    print(f"      ✓ {len(chunking_result.child_nodes)} child nodes")
    print(f"      ✓ {len(chunking_result.parent_nodes)} parent nodes")
    print(f"      ✓ Stats: {chunking_result.stats}")

    # ── Element 3: Embedding ──────────────────────────────────────────────────
    print(f"\n[3/4] Embedding into Chroma at '{persist_dir}'...")
    from rag_bot.embedding import EmbeddingEngine

    embedder = EmbeddingEngine(persist_dir=persist_dir, config=config.embedding)
    embedding_result = embedder.embed(chunking_result)

    print(f"      ✓ Embedded {embedding_result.stats.total_nodes_embedded} child nodes")
    print(f"      ✓ Skipped  {embedding_result.stats.total_nodes_skipped} (low confidence)")
    print(f"      ✓ Summaries generated: {embedding_result.stats.summaries_generated}")
    print(f"      ✓ Embedding cost: ${embedding_result.stats.total_cost_usd:.4f}")
    print(f"      ✓ Summary cost:   ${embedding_result.stats.summary_cost_usd:.4f}")
    for col_name, col_stats in embedding_result.stats.collection_stats.items():
        print(f"        • {col_name}: {col_stats.nodes_upserted} nodes")

    # ── Element 4: Retrieval ──────────────────────────────────────────────────
    print(f"\n[4/4] Retrieving for query: '{query}'")
    from rag_bot.retrieval import RetrievalEngine

    retriever = RetrievalEngine(
        chroma_collections=embedding_result.chroma_collections,
        document_store=embedding_result.document_store,
        child_nodes=chunking_result.child_nodes,
        config=config.retrieval,
    )
    result = retriever.retrieve(query)

    print(f"\n      ✓ Query classified as: '{result.stats.query_classification}'")
    print(f"      ✓ RRF merged:    {result.stats.rrf_merged} candidates")
    print(f"      ✓ After rerank:  {result.stats.after_rerank}")
    print(f"      ✓ Final chunks:  {result.stats.after_dedup}")
    print(f"      ✓ Cache hit:     {result.stats.cache_hit}")

    print(f"\n{'─' * 60}")
    print(f"  Top Retrieved Chunks")
    print(f"{'─' * 60}")
    for i, chunk in enumerate(result.chunks, 1):
        print(f"\n  [{i}] Cohere score: {chunk.cohere_score:.3f} ({chunk.confidence} confidence)")
        print(f"      Collection:   {chunk.collection_name}")
        print(f"      Source:       {chunk.child_node.metadata.get('file_name', 'unknown')}, "
              f"page {chunk.child_node.metadata.get('page_number', '?')}")
        print(f"      Is summary:   {chunk.is_summary}")
        print(f"      Context ({len(chunk.context_text)} chars):")
        preview = chunk.context_text[:300].replace("\n", " ")
        print(f"      \"{preview}...\"")

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = round(time.time() - total_start, 2)
    total_cost = (
        embedding_result.stats.total_cost_usd +
        embedding_result.stats.summary_cost_usd
    )
    print(f"\n{'═' * 60}")
    print(f"  Smoke Test Complete")
    print(f"  Total time:  {elapsed}s")
    print(f"  Total cost:  ${total_cost:.4f} (embedding + summaries)")
    print(f"  Has high-confidence result: {result.has_high_confidence}")
    print(f"{'═' * 60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG Bot end-to-end smoke test")
    parser.add_argument("--pdf", required=True, help="Path to PDF file")
    parser.add_argument("--query", required=True, help="Test query")
    parser.add_argument("--persist-dir", default="data/smoke_test_chroma",
                        help="Chroma persistence directory")
    args = parser.parse_args()

    run(
        pdf_path=args.pdf,
        query=args.query,
        persist_dir=args.persist_dir,
    )