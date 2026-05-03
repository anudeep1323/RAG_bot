"""
FastAPI backend for the RAG Bot UI.

Fixes:
1. Index reload on startup — if data/ui_chroma exists, reloads automatically
2. Conversation memory — server-side ConversationMemory passed to generation
3. Context window management — memory trimming handled by ConversationMemory

Endpoints:
    POST /ingest        — upload and index a document (Elements 1-3)
    POST /query         — ask a question (Elements 4-5)
    DELETE /memory      — clear conversation memory
    GET  /health        — health check + current state

Run with:
    uvicorn scripts.server:app --reload --port 8001
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional, Dict
import tempfile
import shutil

from rag_bot.config import get_config
from rag_bot.ingestion import DocumentIngester
from rag_bot.chunking import ChunkingEngine
from rag_bot.embedding import EmbeddingEngine
from rag_bot.embedding.store import get_or_create_collections
from rag_bot.retrieval import RetrievalEngine
from rag_bot.generation import GenerationEngine
from rag_bot.generation.memory import ConversationMemory

app = FastAPI(title="RAG Bot", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ui_path = Path(__file__).parent.parent / "ui"
if ui_path.exists():
    app.mount("/ui", StaticFiles(directory=str(ui_path), html=True), name="ui")

config = get_config()
PERSIST_DIR = "data/ui_chroma"

# ── Pipeline state ─────────────────────────────────────────────────────────
pipeline_state = {
    "retriever": None,
    "generator": None,
    "doc_name": None,
    "doc_pages": 0,
    "doc_chunks": 0,
    "doc_elements": 0,
    "indexed": False,
}

memory = ConversationMemory(max_turns=10)


# ── Startup: reload index from disk ───────────────────────────────────────
@app.on_event("startup")
async def reload_index_on_startup():
    """
    Reload existing Chroma index on startup so queries work immediately
    without re-ingesting on every server restart.
    """
    chroma_path = Path(PERSIST_DIR)
    docstore_path = chroma_path / "docstore.json"

    if not chroma_path.exists():
        return

    try:
        import chromadb
        from chromadb.config import Settings
        from llama_index.core.schema import TextNode, NodeRelationship, RelatedNodeInfo
        from llama_index.core.storage.docstore import SimpleDocumentStore

        print(f"[startup] Reloading index from {PERSIST_DIR}...")

        chroma_client = chromadb.PersistentClient(
            path=PERSIST_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
        collections = get_or_create_collections(chroma_client)

        # Reconstruct child nodes from Chroma for BM25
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
                parent_id = metadata.get("parent_node_id")
                if parent_id:
                    node.relationships[NodeRelationship.PARENT] = RelatedNodeInfo(
                        node_id=parent_id
                    )
                child_nodes.append(node)

        # Load persisted docstore
        docstore = SimpleDocumentStore()
        if docstore_path.exists():
            docstore = SimpleDocumentStore.from_persist_path(str(docstore_path))
            print(f"[startup] Loaded docstore from {docstore_path}")
        else:
            docstore.add_documents(child_nodes)

        retriever = RetrievalEngine(
            chroma_collections=collections,
            document_store=docstore,
            child_nodes=child_nodes,
            config=config.retrieval,
        )
        generator = GenerationEngine(config=config.generation)

        doc_name = "previously indexed document"
        if child_nodes:
            doc_name = child_nodes[0].metadata.get("file_name", doc_name)

        pipeline_state.update({
            "retriever": retriever,
            "generator": generator,
            "doc_name": doc_name,
            "doc_chunks": len(child_nodes),
            "indexed": True,
        })
        print(f"[startup] Ready — {len(child_nodes)} nodes, doc: {doc_name}")

    except Exception as e:
        print(f"[startup] Could not reload index: {e}")


# ── Models ─────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str
    history: Optional[List[Dict[str, str]]] = []
    params: Optional[Dict] = {}


class ParamsRequest(BaseModel):
    vector_top_k: int = 20
    bm25_top_k: int = 20
    rerank_top_k: int = 5
    min_score: float = 0.10
    temperature: float = 0.0
    max_tokens: int = 1500
    history_turns: int = 10


class QueryResponse(BaseModel):
    answer: str
    synthesis_mode: str
    answer_confidence: str
    chunks_used: int
    tokens_used: int
    cost_usd: float
    fallback_triggered: bool
    citations: List[dict]
    retrieval: dict
    memory_turns: int


# ── Endpoints ──────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status": "ok",
        "indexed": pipeline_state["indexed"],
        "document": pipeline_state["doc_name"],
        "chunks": pipeline_state["doc_chunks"],
        "memory_turns": memory.turn_count,
        "memory_tokens": memory.total_tokens,
        "memory_budget": f"{memory.total_tokens}/{memory.token_budget}",
    }


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    """Upload and index a document through Elements 1-3."""
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        ingester = DocumentIngester(config=config.ingestion)
        elements = ingester.ingest(tmp_path)

        chunker = ChunkingEngine(config=config.chunking)
        chunking_result = chunker.chunk(elements)
        
        # Fix filename metadata — replace temp path with original filename
        original_filename = file.filename
        for node in chunking_result.child_nodes + chunking_result.parent_nodes:
            node.metadata['file_name'] = original_filename
            node.metadata['filename'] = original_filename
            
        embedder = EmbeddingEngine(persist_dir=PERSIST_DIR, config=config.embedding)
        embedding_result = embedder.embed(chunking_result)

        # Persist docstore for future restarts
        docstore_path = Path(PERSIST_DIR) / "docstore.json"
        embedding_result.document_store.persist(str(docstore_path))

        retriever = RetrievalEngine(
            chroma_collections=embedding_result.chroma_collections,
            document_store=embedding_result.document_store,
            child_nodes=chunking_result.child_nodes,
            config=config.retrieval,
        )
        generator = GenerationEngine(config=config.generation)

        # Clear memory when switching documents
        memory.clear()

        pipeline_state.update({
            "retriever": retriever,
            "generator": generator,
            "doc_name": file.filename,
            "doc_pages": len(set(e.metadata.get("page_number", 0) for e in elements)),
            "doc_chunks": len(chunking_result.child_nodes),
            "doc_elements": len(elements),
            "indexed": True,
        })

        collections = {
            name: col.count()
            for name, col in embedding_result.chroma_collections.items()
            if col.count() > 0
        }

        return {
            "status": "ok",
            "filename": file.filename,
            "pages": pipeline_state["doc_pages"],
            "elements": len(elements),
            "chunks": len(chunking_result.child_nodes),
            "collections": ", ".join(f"{k}({v})" for k, v in collections.items()),
            "cost_usd": embedding_result.stats.grand_total_cost_usd,
        }

    finally:
        Path(tmp_path).unlink(missing_ok=True)


@app.post("/params")
def update_params(req: ParamsRequest):
    """Update pipeline parameters from the UI."""
    memory.max_turns = req.history_turns
    return {"status": "ok", "params": req.dict()}


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    """Run a query through Elements 4-5 with conversation memory and live params."""
    if not pipeline_state["retriever"]:
        raise HTTPException(
            status_code=400,
            detail="No document indexed. Upload a document first."
        )

    retriever = pipeline_state["retriever"]
    generator = pipeline_state["generator"]

    # Apply per-request params directly to the components that use them
    params = req.params or {}
    if params:
        # Retrieval params — set directly on the components that read them at call time
        retriever.hybrid_searcher.vector_top_k = params.get("vector_top_k", 20)
        retriever.hybrid_searcher.bm25_top_k = params.get("bm25_top_k", 20)
        retriever.reranker.top_n = params.get("rerank_top_k", 5)
        retriever.reranker.min_score = params.get("min_score", 0.10)

        # Generation params — patch config on both engine and synthesizer
        from dataclasses import replace
        patched_gen = replace(
            config.generation,
            temperature=params.get("temperature", config.generation.temperature),
            max_tokens=params.get("max_tokens", config.generation.max_tokens),
        )
        generator.config = patched_gen
        generator.synthesizer.config = patched_gen

        # Memory params
        memory.max_turns = params.get("history_turns", 10)

    retriever = pipeline_state["retriever"]
    generator = pipeline_state["generator"]

    # Retrieve
    retrieval_result = retriever.retrieve(req.query)

    # Generate — inject trimmed conversation history
    generation_result = generator.generate(
        query=req.query,
        retrieval_result=retrieval_result,
        history=memory.to_messages(),
    )

    # Store this turn in memory
    memory.add("user", req.query)
    memory.add("assistant", generation_result.answer)

    citations = [
        {
            "index": c.index,
            "source": c.source,
            "page": c.page,
            "cohere_score": c.cohere_score,
            "confidence": c.confidence,
            "excerpt": c.excerpt,
        }
        for c in generation_result.citations
    ]

    retrieval_trace = {
        "classification": retrieval_result.stats.query_classification,
        "rrf_candidates": retrieval_result.stats.rrf_merged,
        "after_rerank": retrieval_result.stats.after_rerank,
        "final_chunks": retrieval_result.stats.after_dedup,
        "duration": retrieval_result.stats.duration_seconds,
        "cache_hit": retrieval_result.stats.cache_hit,
    }

    return QueryResponse(
        answer=generation_result.answer,
        synthesis_mode=generation_result.synthesis_mode,
        answer_confidence=generation_result.answer_confidence,
        chunks_used=generation_result.chunks_used,
        tokens_used=generation_result.tokens_used,
        cost_usd=generation_result.cost_usd,
        fallback_triggered=generation_result.fallback_triggered,
        citations=citations,
        retrieval=retrieval_trace,
        memory_turns=memory.turn_count,
    )


@app.delete("/memory")
def clear_memory():
    """Clear conversation memory."""
    memory.clear()
    return {"status": "ok", "turns_cleared": memory.turn_count}