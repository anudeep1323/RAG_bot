# RAG Bot

Production-grade Retrieval-Augmented Generation system with adaptive, content-aware chunking. Transforms raw documents into an intelligent Q&A pipeline with hybrid search, cross-encoder reranking, conversation memory, and automated evaluation.

**Stack:** LangChain loaders → LlamaIndex indexing → Chroma vector store → OpenAI GPT-4o + Cohere reranker → FastAPI backend → custom dark-mode UI

## Build Status

```
Element 1: Document Ingestion + Content Detection    ✅ Complete
Element 2: Adaptive Chunking Engine                  ✅ Complete
Element 3: Embedding + Vector Store (Chroma)         ✅ Complete
Element 4: Retrieval (hybrid search + reranking)     ✅ Complete
Element 5: Generation + Answer Synthesis             ✅ Complete
Element 6: Evaluation + Testing (RAGAS)              ✅ Complete
Element 7: Chat Interface + Orchestration            ✅ Complete
```

---

## Table of Contents

- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Architecture Overview](#architecture-overview)
- [Pipeline Deep Dive](#pipeline-deep-dive)
  - [Element 1: Document Ingestion](#element-1-document-ingestion)
  - [Element 2: Adaptive Chunking](#element-2-adaptive-chunking)
  - [Element 3: Embedding & Vector Store](#element-3-embedding--vector-store)
  - [Element 4: Hybrid Retrieval](#element-4-hybrid-retrieval)
  - [Element 5: Answer Generation](#element-5-answer-generation)
  - [Element 6: Evaluation](#element-6-evaluation)
- [API Reference](#api-reference)
- [Python SDK Usage](#python-sdk-usage)
- [Configuration](#configuration)
- [Key Data Structures](#key-data-structures)
- [Testing](#testing)
- [Deployment](#deployment)
- [System Dependencies](#system-dependencies)

---

## Quick Start

```bash
# 1. Clone and enter project
cd RAG_bot

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate    # Mac/Linux
# venv\Scripts\activate     # Windows

# 3. Install in editable mode (includes dev dependencies)
pip install -e ".[dev]"

# 4. Set up API keys
cp .env.example .env
# Edit .env — add OPENAI_API_KEY (required), COHERE_API_KEY (optional)

# 5. Ingest a document
python scripts/ingest.py path/to/document.pdf

# 6. Query the index
python scripts/query.py --query "What is the main finding?"

# 7. Start the server + open UI
uvicorn scripts.server:app --reload --port 8001
# Open ui/index.html in a browser

# 8. Run tests
make test
```

---

## Project Structure

```
RAG_bot/
├── src/rag_bot/                    # Installable Python package (v0.1.0)
│   ├── __init__.py
│   ├── config.py                   # Central typed config (dataclasses + .env)
│   ├── types.py                    # Shared enums: ContentType, ExtractedElement
│   ├── logger.py                   # Structured logging setup
│   │
│   ├── ingestion/                  # Element 1: Document loading & content detection
│   │   ├── engine.py               # DocumentIngester — routes files to loaders
│   │   ├── loaders.py              # File-type loaders (PDF, DOCX, PPTX, CSV, image, code)
│   │   └── vision.py               # GPT-4o image/chart description service
│   │
│   ├── chunking/                   # Element 2: Content-aware splitting
│   │   ├── engine.py               # ChunkingEngine — orchestrates strategies
│   │   └── strategies.py           # 7 splitting strategies (one per ContentType)
│   │
│   ├── embedding/                  # Element 3: Embedding & indexing
│   │   ├── engine.py               # EmbeddingEngine — 3-tier Chroma architecture
│   │   ├── store.py                # Chroma collection management
│   │   ├── summarizer.py           # Document-level summaries via GPT-4o
│   │   └── types.py                # EmbeddingResult, EmbeddingStats
│   │
│   ├── retrieval/                  # Element 4: Hybrid search pipeline
│   │   ├── engine.py               # RetrievalEngine — 4-stage orchestrator
│   │   ├── hybrid.py               # Vector + BM25 + RRF fusion
│   │   ├── query.py                # Query classification, multi-query, HyDE
│   │   ├── expander.py             # Parent node expansion
│   │   ├── reranker.py             # Cohere cross-encoder reranking
│   │   └── types.py                # RetrievedChunk, QueryVariants
│   │
│   ├── generation/                 # Element 5: LLM answer synthesis
│   │   ├── engine.py               # GenerationEngine
│   │   ├── synthesizer.py          # 3 synthesis modes (compact/refine/tree_summarize)
│   │   ├── citations.py            # Citation extraction & confidence scoring
│   │   ├── memory.py               # Conversation memory with token-budget trimming
│   │   └── types.py                # GenerationResult, Citation
│   │
│   └── evaluation/                 # Element 6: RAGAS-based evaluation
│       ├── engine.py               # EvaluationEngine
│       ├── ragas_eval.py           # RAGAS metric runners
│       ├── test_cases.py           # Auto-generated test case pipeline
│       └── types.py                # TestCase, EvaluationResult
│
├── scripts/
│   ├── ingest.py                   # CLI: ingest documents into the index
│   ├── query.py                    # CLI: query an existing index
│   ├── server.py                   # FastAPI backend (Elements 4–5 served as API)
│   └── smoke_test.py               # End-to-end pipeline test with timing + cost report
│
├── tests/
│   ├── unit/                       # One test file per element
│   │   ├── test_ingestion.py
│   │   ├── test_chunking.py
│   │   ├── test_embedding.py
│   │   ├── test_retrieval.py
│   │   ├── test_generation.py
│   │   └── test_evaluation.py
│   ├── integration/                # Cross-element pipeline tests
│   └── fixtures/                   # Sample PDFs, DOCX, CSV for tests
│
├── ui/
│   └── index.html                  # Dark-mode chat UI with parameter tuning panel
│
├── data/
│   ├── raw/                        # Drop input documents here
│   ├── processed/                  # Chroma vector DB (persistent)
│   ├── ui_chroma/                  # Server's persistent index (loaded on startup)
│   └── smoke_test_chroma/          # Test index (safe to delete)
│
├── .env.example                    # API key template
├── pyproject.toml                  # Build config + all dependencies
├── Dockerfile                      # Python 3.11 + Tesseract OCR
├── Makefile                        # Common dev commands
└── conftest.py                     # Pytest path setup
```

---

## Architecture Overview

```
                         ┌─────────────────────────────────────────────┐
                         │              RAG Bot Pipeline                │
                         └─────────────────────────────────────────────┘

  Any document                                              User query
  (PDF/DOCX/PPTX/                                          │
   CSV/image/code/text)                                    ▼
       │                                        ┌─────────────────────┐
       ▼                                        │  Query Processing   │
  ┌─────────────┐                               │  - Classification   │
  │  Element 1  │ ExtractedElement[]             │  - Multi-query      │
  │  Ingestion  │──────────────────────────────►│  - HyDE generation  │
  └─────────────┘                               └─────────┬───────────┘
       │ content_type per element                         │
       ▼                                                  ▼
  ┌─────────────┐                               ┌─────────────────────┐
  │  Element 2  │ TextNode[]                    │    Element 4        │
  │  Chunking   │──────────────────────────────►│  Hybrid Retrieval   │
  └─────────────┘                               │  - Vector search    │
       │ parent-child relationships              │  - BM25 search      │
       ▼                                        │  - RRF fusion       │
  ┌─────────────┐                               │  - Cohere reranking │
  │  Element 3  │ EmbeddingResult               │  - Parent expansion │
  │  Embedding  │──────────────────────────────►└─────────┬───────────┘
  └─────────────┘                                         │ RetrievedChunk[]
       │ 5 Chroma collections                             ▼
       │ + document store                      ┌─────────────────────┐
       │ + summary index                       │    Element 5        │
       └──────────────────────────────────────►│    Generation       │
                                               │  - compact/refine/  │
                                               │    tree_summarize   │
                                               │  - citations        │
                                               │  - memory context   │
                                               └─────────┬───────────┘
                                                         │ GenerationResult
                                                         ▼
                                               ┌─────────────────────┐
                                               │    Element 6        │
                                               │    Evaluation       │
                                               │  - RAGAS metrics    │
                                               │  - auto test cases  │
                                               └─────────────────────┘
```

---

## Pipeline Deep Dive

### Element 1: Document Ingestion

**Module:** `src/rag_bot/ingestion/`
**Entry point:** `DocumentIngester.ingest(path) → list[ExtractedElement]`

The ingester auto-detects file type and content type, routing each page/element to the appropriate loader.

#### Supported File Types

| File Type | Extensions | Loader |
|-----------|-----------|--------|
| PDF | `.pdf` | PyMuPDF (fitz) with table detection |
| Word | `.docx` | python-docx with table extraction |
| PowerPoint | `.pptx` | python-pptx, slide-by-slide |
| Tabular | `.csv`, `.xlsx`, `.tsv` | pandas |
| Images | `.jpg`, `.png`, `.gif`, `.bmp`, `.tiff` | Pillow + GPT-4o vision |
| Source code | `.py`, `.js`, `.java`, `.go`, `.rs`, etc. | Language-aware loader |
| Plain text | `.txt`, `.md` | Direct UTF-8 read |

#### Content Type Detection

Each extracted element receives a `ContentType` label that determines its chunking strategy downstream:

| ContentType | Detection Logic | Downstream Strategy |
|-------------|----------------|---------------------|
| `STRUCTURED_TEXT` | Text with Markdown-style headings detected | Hierarchical splitting |
| `TEXT` | Plain prose, no heading structure | Semantic splitting |
| `TABLE` | PDF table regions / DOCX table nodes / CSV rows | Row-group splitting |
| `IMAGE_DESCRIPTION` | Image files or embedded PDF images | GPT-4o → text splitting |
| `SCANNED_TEXT` | Pages with low text density → OCR triggered | OCR → recursive splitting |
| `SLIDE` | PPTX elements | One node per slide |
| `CODE` | Source code files | Language-aware splitting |

#### Vision Service

Images and charts are described by GPT-4o-mini before entering the pipeline. The vision prompt extracts:
- Chart/diagram type
- Axis labels and data values
- Trends and patterns
- Key insight in one sentence

This converts visual information into searchable text nodes with full context.

---

### Element 2: Adaptive Chunking

**Module:** `src/rag_bot/chunking/`
**Entry point:** `ChunkingEngine.chunk(elements) → ChunkingResult`

The chunking engine applies a different splitting strategy per `ContentType`, then builds parent-child relationships between chunks.

#### Chunking Strategies

**Strategy 1 — Structured Text (with headings)**
- Pass 1: `MarkdownHeaderTextSplitter` splits on `#`, `##`, `###` hierarchy
- Pass 2: `RecursiveCharacterTextSplitter` for any section exceeding the size limit
- Metadata carries section hierarchy (h1 → h2 → h3)

**Strategy 2 — Plain Text (semantic)**
- Sentence embeddings computed, cosine similarity measured between adjacent sentences
- Topic boundaries detected at the 95th percentile breakpoint
- Fallback to recursive splitting if embeddings are unavailable
- Preserves narrative coherence across chunk boundaries

**Strategy 3 — Tables**
- Loaders already emit pre-chunked row groups
- Wrapped as `Chunk` objects with `row_range` metadata
- Schema (column names) prepended to every chunk for standalone readability

**Strategy 4 — Image Descriptions**
- GPT-4o text output treated as prose
- Semantic splitting applied to preserve figure context
- Figure captions kept together with descriptions

**Strategy 5 — Code**
- Language-aware splitting respects indentation levels and function boundaries
- Overlap preserves function signatures across chunk boundaries
- Language tag added to metadata for typed retrieval

**Strategy 6 — Scanned Text (OCR output)**
- Recursive character splitting only (OCR quality too variable for semantic)
- Larger overlap to compensate for OCR noise

**Strategy 7 — Slides**
- One `TextNode` per slide
- `slide_number` and `slide_title` preserved in metadata

#### Quality Gate

After splitting, every chunk passes through a quality filter that:
- Drops chunks shorter than 50 characters
- Deduplicates chunks with >95% similarity
- Prepends contextual headers for standalone readability

#### Parent-Child Relationships

Each child chunk (≈512 chars, used for embedding) is linked to a parent chunk (≈2048 chars, used for context). At retrieval time, the system retrieves by child (precision) but returns the parent (informativeness). This is the "small-to-big" retrieval pattern.

---

### Element 3: Embedding & Vector Store

**Module:** `src/rag_bot/embedding/`
**Entry point:** `EmbeddingEngine.embed(chunking_result) → EmbeddingResult`

A three-tier architecture that separates what gets embedded from what gets stored.

#### Tier 1 — Child Node Embeddings (Chroma)

Child chunks are embedded in batches of 512 using `text-embedding-3-large` (3072 dimensions) and stored in five type-specific Chroma collections:

| Collection | Content |
|------------|---------|
| `prose` | TEXT + STRUCTURED_TEXT chunks |
| `tables` | TABLE chunks |
| `code` | CODE chunks |
| `images` | IMAGE_DESCRIPTION chunks |
| `slides` | SLIDE chunks |

Separate collections give typed queries access to the right vector space without cross-contamination.

#### Tier 2 — Parent Nodes (Document Store)

Parent chunks are stored in a `SimpleDocumentStore` without embedding. They are only retrieved when a child chunk is matched and the system expands to its parent for broader context. Persisted to disk for server restarts.

#### Tier 3 — Document Summaries (Summary Index)

GPT-4o generates 2–3 summaries per document (≈500 tokens each), which are embedded in a separate `summaries` Chroma collection. These are used for broad, high-level queries where no single chunk has high relevance.

#### Cost Tracking

Every embedding call logs estimated USD cost based on OpenAI's public pricing (`text-embedding-3-large`: $0.13/1M tokens). The `EmbeddingStats` object surfaces total tokens, cost, and batch count.

---

### Element 4: Hybrid Retrieval

**Module:** `src/rag_bot/retrieval/`
**Entry point:** `RetrievalEngine.retrieve(query) → RetrievalResult`

A four-stage pipeline that maximises both precision and recall before passing chunks to the LLM.

#### Stage 0 — Query Processing

Before any search runs, the query is transformed:

1. **Classification** — Query type (`code` / `table` / `broad` / `prose`) routes to the correct Chroma collection.
2. **Multi-query generation** — GPT-4o-mini rephrases the query 3 ways to improve BM25 recall.
3. **HyDE** — GPT-4o-mini generates a hypothetical answer document; its embedding is used for vector search instead of the raw query. This pushes the search vector into the answer space rather than the question space.
4. **Caching** — Query variants are LRU-cached to avoid redundant LLM calls on follow-ups.

#### Stage 1 — Hybrid Search

Two independent searches run in parallel:

- **Vector search:** HyDE embedding → cosine similarity → top-20 from the target Chroma collection
- **BM25:** All query variants (original + 3 rephrasings) → keyword match → top-20 from the full node corpus

Results are merged with **Reciprocal Rank Fusion (RRF)**:

```
rrf_score = Σ  1 / (k + rank_i)    where k = 60
```

RRF is rank-order-only — it doesn't care about raw scores, which makes it robust to score scale differences between vector and BM25.

#### Stage 2 — Cohere Reranking

The top ~40 RRF candidates are passed to the **Cohere cross-encoder**, which reads the full (query, chunk) pair and scores relevance directly. The top-5 chunks above a minimum confidence threshold (0.15) are kept. This stage dramatically improves precision.

If no Cohere API key is configured, the system falls back to top-5 by RRF score.

#### Stage 3 — Parent Expansion

For each top-5 chunk:
1. Walk `NodeRelationship.PARENT` to find the parent chunk
2. Replace child text with parent text (larger context window)
3. Deduplicate by `parent_node_id` (multiple children may share a parent)

For broad queries where no chunk exceeds medium confidence, the system falls back to the `summaries` collection.

#### Output

Each `RetrievedChunk` carries full scoring metadata:

```
vector_rank | bm25_rank | rrf_score | cohere_score | confidence (high/medium/low)
```

---

### Element 5: Answer Generation

**Module:** `src/rag_bot/generation/`
**Entry point:** `GenerationEngine.generate(query, retrieval_result, history) → GenerationResult`

#### Fallback Check

If the maximum Cohere score across all retrieved chunks is below 0.15, a canned "I don't have enough information" response is returned immediately. This prevents hallucination and saves GPT-4o cost when the retrieval failed.

#### Synthesis Modes

The synthesizer selects a mode based on chunk count:

| Chunks | Mode | How it works |
|--------|------|-------------|
| ≤ 3 | `compact` | All chunks fit in one prompt; single GPT-4o call |
| 4–10 | `refine` | Start with first chunk answer, iteratively refine with each subsequent chunk |
| > 10 | `tree_summarize` | Hierarchical: summarise groups of chunks, then summarise summaries |

#### Citation System

Every chunk is assigned a citation number `[1]`, `[2]`, … before the prompt is built. The LLM is instructed to use these inline. After generation:

1. Citation markers `[N]` are extracted from the answer text with a regex
2. Each `[N]` is resolved back to its source chunk's metadata (filename, page number, section)
3. A confidence label (`high` / `medium` / `low`) is assigned based on the average Cohere score of cited chunks

#### Conversation Memory

The FastAPI server maintains per-session conversation history. The `ConversationMemory` class:
- Stores the last N turns as `{"role": "user"/"assistant", "content": "..."}` objects
- Trims history to fit within a configurable token budget (default 15,000 tokens)
- Injects history as chat context so follow-up questions resolve correctly

Memory can be cleared via `DELETE /memory`.

---

### Element 6: Evaluation

**Module:** `src/rag_bot/evaluation/`
**Entry point:** `EvaluationEngine.evaluate(documents) → EvaluationResult`

#### Automated Test Case Generation

GPT-4o reads document samples and generates 10–15 realistic Q&A test cases that cover:
- Factual recall questions
- Reasoning questions
- Edge cases (dates, numbers, comparisons)

Each test case has a question, expected answer, and the relevant source passage.

#### RAGAS Metrics

Each test case runs through the full pipeline (retrieve → generate), then is scored on four RAGAS metrics:

| Metric | What it measures |
|--------|-----------------|
| `faithfulness` | Does the answer only use information from the retrieved context? |
| `answer_relevance` | How relevant is the answer to the question? |
| `context_precision` | Are retrieved chunks actually relevant to the question? |
| `context_recall` | Does the retrieved context cover all information needed for the answer? |

Results are aggregated into a summary with pass/fail per test case and total cost.

---

## API Reference

Start the server:
```bash
uvicorn scripts.server:app --reload --port 8001
```

### `POST /ingest`

Upload and index a document.

**Request:** `multipart/form-data`
- `file` — any supported document type

**Response:**
```json
{
  "status": "success",
  "elements_extracted": 42,
  "chunks_created": 127,
  "nodes_embedded": 127,
  "cost_usd": 0.0031
}
```

---

### `POST /query`

Ask a question against the indexed documents.

**Request:**
```json
{
  "query": "What is the main finding of the report?",
  "top_k": 5,
  "temperature": 0.0
}
```

**Response:**
```json
{
  "answer": "The main finding is... [1][2]",
  "citations": [
    {
      "number": 1,
      "filename": "report.pdf",
      "page": 4,
      "section": "Executive Summary",
      "confidence": "high"
    }
  ],
  "synthesis_mode": "compact",
  "answer_confidence": "high",
  "chunks_used": 3,
  "tokens_used": 1842,
  "cost_usd": 0.0092
}
```

---

### `POST /params`

Update retrieval and generation parameters at runtime without restarting the server.

**Request:**
```json
{
  "top_k": 10,
  "temperature": 0.2,
  "rerank_top_k": 7
}
```

---

### `DELETE /memory`

Clear the current session's conversation history.

---

### `GET /health`

Returns server status and current configuration.

---

## Python SDK Usage

Use the pipeline programmatically without the server:

```python
from rag_bot.ingestion import DocumentIngester
from rag_bot.chunking import ChunkingEngine
from rag_bot.embedding import EmbeddingEngine
from rag_bot.retrieval import RetrievalEngine
from rag_bot.generation import GenerationEngine

# 1. Ingest
ingester = DocumentIngester()
elements = ingester.ingest("annual_report.pdf")
# elements: list[ExtractedElement], each with .content and .content_type

# 2. Chunk
chunker = ChunkingEngine()
chunking_result = chunker.chunk(elements)
# chunking_result.child_nodes: list[TextNode] (embedded)
# chunking_result.parent_nodes: list[TextNode] (context expansion)

# 3. Embed & index
embedder = EmbeddingEngine(persist_dir="data/chroma")
embedding_result = embedder.embed(chunking_result)
# embedding_result.chroma_collections: dict[str, Collection]
# embedding_result.document_store: SimpleDocumentStore

# 4. Retrieve
retriever = RetrievalEngine(
    chroma_collections=embedding_result.chroma_collections,
    document_store=embedding_result.document_store,
    child_nodes=chunking_result.child_nodes,
)
retrieval_result = retriever.retrieve("What are the key risks?")

# 5. Generate
generator = GenerationEngine()
result = generator.generate(
    query="What are the key risks?",
    retrieval_result=retrieval_result,
    history=[],  # pass previous turns for multi-turn conversations
)

print(result.formatted_answer())
# → The key risks identified are... [1][2]
# → Sources: [1] annual_report.pdf p.12 — Risk Factors
```

---

## Configuration

All settings live in `src/rag_bot/config.py` as typed dataclasses with sensible defaults. Secrets are loaded from `.env`.

```python
from rag_bot.config import get_config

config = get_config()
```

### Ingestion Config

| Setting | Default | Description |
|---------|---------|-------------|
| `ocr_enabled` | `True` | Enable Tesseract OCR for scanned pages |
| `vision_model` | `"gpt-4o-mini"` | Model for image/chart descriptions |
| `table_max_rows_whole` | `30` | Max rows before a table is split into row groups |

### Chunking Config

| Setting | Default | Description |
|---------|---------|-------------|
| `structured_chunk_size` | `512` | Target chars for structured text chunks |
| `semantic_breakpoint_percentile` | `95` | Sensitivity of semantic boundary detection |
| `min_chunk_length` | `50` | Minimum chars; shorter chunks are dropped |
| `parent_chunk_size` | `2048` | Size of parent chunks for context expansion |

### Embedding Config

| Setting | Default | Description |
|---------|---------|-------------|
| `model` | `"text-embedding-3-large"` | OpenAI embedding model |
| `dimensions` | `3072` | Embedding dimensionality |
| `batch_size` | `512` | Nodes per embedding API call |
| `vector_store_path` | `"./data/processed/chroma_db"` | Chroma persistence directory |

### Retrieval Config

| Setting | Default | Description |
|---------|---------|-------------|
| `vector_top_k` | `20` | Candidates from vector search |
| `bm25_top_k` | `20` | Candidates from BM25 search |
| `rerank_top_k` | `5` | Final chunks after Cohere reranking |
| `min_confidence` | `0.15` | Cohere score threshold; below this triggers fallback |

### Generation Config

| Setting | Default | Description |
|---------|---------|-------------|
| `model` | `"gpt-4o"` | LLM for answer synthesis |
| `temperature` | `0.0` | Sampling temperature (0 = deterministic) |
| `max_tokens` | `1500` | Max tokens in generated answer |
| `memory_token_budget` | `15000` | Token budget for conversation history |

### Environment Variables (`.env`)

```bash
OPENAI_API_KEY=sk-...          # Required
COHERE_API_KEY=...             # Optional — enables cross-encoder reranking
LLAMA_CLOUD_API_KEY=...        # Optional — enables LlamaParse for complex PDFs
```

---

## Key Data Structures

### `ExtractedElement` (Element 1 output)

```python
@dataclass
class ExtractedElement:
    content: str                   # raw text or markdown
    content_type: ContentType      # enum: TEXT, TABLE, IMAGE_DESCRIPTION, ...
    metadata: dict                 # filename, page_number, source, file_type, ...
```

### `TextNode` (Elements 2–3, LlamaIndex standard)

```python
# LlamaIndex TextNode
node.id_         # unique identifier
node.text        # chunk content
node.metadata    # enriched with all source info
node.relationships = {
    NodeRelationship.PARENT:   RelatedNodeInfo,  # pointer to parent chunk
    NodeRelationship.NEXT:     RelatedNodeInfo,
    NodeRelationship.PREVIOUS: RelatedNodeInfo,
}
```

### `RetrievedChunk` (Element 4 output)

```python
@dataclass
class RetrievedChunk:
    child_node: TextNode      # small chunk used for retrieval
    parent_node: TextNode     # large chunk used as LLM context
    cohere_score: float       # cross-encoder relevance score (0–1)
    vector_rank: int          # rank in vector search results
    bm25_rank: int            # rank in BM25 results
    rrf_score: float          # reciprocal rank fusion score
    collection_name: str      # which Chroma collection matched
    confidence: str           # "high" (≥0.7) / "medium" (≥0.4) / "low"
```

### `GenerationResult` (Element 5 output)

```python
@dataclass
class GenerationResult:
    answer: str                    # answer text with [N] citation markers
    citations: list[Citation]      # resolved source references
    synthesis_mode: str            # "compact" | "refine" | "tree_summarize"
    answer_confidence: str         # avg confidence of cited chunks
    chunks_used: int
    tokens_used: int
    cost_usd: float
    fallback_triggered: bool       # True if context was insufficient
```

---

## Testing

### Run Tests

```bash
make test           # all tests
make test-unit      # unit tests only
make test-cov       # with HTML coverage report
```

### Test Structure

| File | Element tested |
|------|---------------|
| `tests/unit/test_ingestion.py` | ContentType detection, loader correctness |
| `tests/unit/test_chunking.py` | Chunk quality gate, strategy routing |
| `tests/unit/test_embedding.py` | Batching, metadata sanitization, tier separation |
| `tests/unit/test_retrieval.py` | RRF scoring, reranker fallback, parent expansion |
| `tests/unit/test_generation.py` | Synthesis mode selection, citation extraction, fallback |
| `tests/unit/test_evaluation.py` | RAGAS metric calculation, test case generation |
| `tests/integration/` | End-to-end pipeline, index persistence, memory trimming |

### Smoke Test

Runs the full pipeline on real documents with timing and cost reporting:

```bash
python scripts/smoke_test.py
```

---

## Deployment

### Local (development)

```bash
uvicorn scripts.server:app --reload --port 8001
# Open ui/index.html in a browser
```

### Docker

```bash
make docker-build
make docker-run   # exposes port 8501
```

The `Dockerfile` builds on Python 3.11-slim and installs Tesseract OCR in the same layer as system packages.

### Environment Checklist

- [ ] `OPENAI_API_KEY` set in `.env`
- [ ] `COHERE_API_KEY` set (optional, but enables better reranking)
- [ ] Tesseract installed (only needed for scanned PDFs)
- [ ] `data/ui_chroma/` directory exists (server loads index from here on startup)

---

## System Dependencies

### Tesseract OCR (optional)

Only required for scanned documents. Skip with `--no-ocr` flag.

```bash
# macOS
brew install tesseract

# Ubuntu / Debian
sudo apt-get install tesseract-ocr

# Skip OCR at runtime
python scripts/ingest.py file.pdf --no-ocr
```

### Skip Vision (optional)

To avoid GPT-4o-mini costs for images:

```bash
python scripts/ingest.py file.pdf --no-vision
```

---

## Development

```bash
# Install with dev dependencies
pip install -e ".[dev]"

# Code quality
make lint       # ruff check
make format     # ruff format (auto-fix)
make typecheck  # mypy

# Docker
make docker-build
make docker-run
```
