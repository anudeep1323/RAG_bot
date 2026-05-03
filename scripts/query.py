"""
Query script — skips ingestion/chunking/embedding, loads existing index from disk.

Usage:
    python scripts/query.py --query "your question here"
    python scripts/query.py --query "your question" --persist-dir data/smoke_test_chroma

Requires a prior smoke_test.py run to have built the index.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dotenv import load_dotenv
load_dotenv()

from rag_bot.config import get_config
from rag_bot.logger import get_logger

logger = get_logger("query")


def run(query: str, persist_dir: str = "data/smoke_test_chroma") -> None:
    print(f"\n{'═' * 60}")
    print(f"  Query: {query}")
    print(f"{'═' * 60}\n")

    config = get_config()

    # ── Load existing Chroma collections from disk ────────────────────────────
    import chromadb
    from chromadb.config import Settings
    from rag_bot.embedding.store import get_or_create_collections

    print(f"Loading index from '{persist_dir}'...")
    chroma_client = chromadb.PersistentClient(
        path=persist_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    collections = get_or_create_collections(chroma_client)

    # Count what's in the index
    for name, col in collections.items():
        count = col.count()
        if count > 0:
            print(f"  • {name}: {count} nodes")

    # ── Load parent nodes from SimpleDocumentStore ────────────────────────────
    # Rebuild from Chroma metadata since we don't persist the docstore separately
    from llama_index.core.storage.docstore import SimpleDocumentStore
    from llama_index.core.schema import TextNode

    # Reconstruct child nodes from Chroma for BM25
    print("\nReconstructing nodes from index...")
    child_nodes = []
    for col_name, collection in collections.items():
        if col_name == "summaries":
            continue
        count = collection.count()
        if count == 0:
            continue
        results = collection.get(include=["documents", "metadatas"])
        for i, doc_id in enumerate(results["ids"]):
            text = results["documents"][i]
            metadata = results["metadatas"][i] or {}
            node = TextNode(text=text, id_=doc_id, metadata=metadata)
            child_nodes.append(node)

    print(f"  Loaded {len(child_nodes)} child nodes for BM25")

    # Build a simple docstore from child nodes (parent nodes not persisted separately)
    # For this query script, parent expansion falls back to child text
    docstore = SimpleDocumentStore()
    docstore.add_documents(child_nodes)

    # ── Retrieve ──────────────────────────────────────────────────────────────
    from rag_bot.retrieval import RetrievalEngine

    retriever = RetrievalEngine(
        chroma_collections=collections,
        document_store=docstore,
        child_nodes=child_nodes,
        config=config.retrieval,
    )

    print(f"\nRunning retrieval...")
    result = retriever.retrieve(query)

    print(f"\n  Classification: '{result.stats.query_classification}'")
    print(f"  RRF candidates: {result.stats.rrf_merged}")
    print(f"  After rerank:   {result.stats.after_rerank}")
    print(f"  Final chunks:   {result.stats.after_dedup}")
    print(f"  Time:           {result.stats.duration_seconds}s")

    print(f"\n{'─' * 60}")
    print(f"  Results")
    print(f"{'─' * 60}")

    if not result.chunks:
        print("\n  No results found above confidence threshold.")
        return

    for i, chunk in enumerate(result.chunks, 1):
        print(f"\n  [{i}] Cohere score: {chunk.cohere_score:.3f} ({chunk.confidence})")
        print(f"      Collection: {chunk.collection_name}")
        print(f"      Page: {chunk.child_node.metadata.get('page_number', '?')}")
        preview = chunk.context_text[:500].replace("\n", " ")
        print(f"\n      {preview}...")

    print(f"\n{'═' * 60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Query existing RAG index")
    parser.add_argument("--query", required=True, help="Question to ask")
    parser.add_argument("--persist-dir", default="data/smoke_test_chroma",
                        help="Chroma persistence directory")
    args = parser.parse_args()
    run(query=args.query, persist_dir=args.persist_dir)