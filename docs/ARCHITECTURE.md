# Architecture

A RAG agent that answers questions about one document, the Alzheimer's Association report
*2025 Alzheimer's Disease Facts and Figures* (119 pages). Every answer comes only from the report
and cites the section and page.

## System overview

```mermaid
flowchart LR
  subgraph Offline["1 · Ingestion (offline, once)"]
    PDF[paper.pdf] --> DL[Docling<br/>layout · TableFormer · figures]
    DL -->|"text + table chunks<br/>(HybridChunker, 512 tok)"| EMB
    DL -->|29 figure images| VLM[Qwen3-VL-4B<br/>vLLM / vllm-metal]
    VLM -->|figure descriptions| EMB[Embed service<br/>Nemotron-3-Embed-1B]
    EMB -->|2048-d vectors| OS[(OpenSearch<br/>paper_chunks · 393 chunks)]
  end

  subgraph Online["2 · Every question"]
    UI[React UI<br/>/ chat · /admin] -->|/api via Vite proxy| API[FastAPI backend]
    API <-->|session history| R[(Redis)]
    API --> AG[Pydantic AI agent]
    AG -->|embed query| EMB2[Embed service]
    AG -->|hybrid BM25 + k-NN, top 20| OS
    AG -->|cross-encoder → top 5| RR[Nemotron reranker]
    AG -->|passages + question| LLM[nemotron-3-nano 4B<br/>Ollama]
    API -->|one row per exchange| PG[(PostgreSQL)]
  end

  NG[ngrok tunnel] --> UI
```

## Deployment layout

| Layer | Runs where | Components |
|---|---|---|
| Model servers | Native on macOS (Apple GPU / MPS) | Ollama (chat LLM), embed service on :8001 (embeddings + reranker), vLLM on :8000 (vision, ingestion only) |
| Data stores | Docker Compose | PostgreSQL 16, Redis 7, OpenSearch 2.19 |
| Application | Docker Compose (profile `app`) or native | FastAPI backend (:8080, :8081 in Docker), Vite + React frontend (:5173, :3000 in Docker) |
| Public access | ngrok | One HTTPS tunnel to the frontend; Vite proxies `/api` to the backend |

Docker on macOS cannot reach the Apple GPU, so the models run natively and the containers reach
them through `host.docker.internal`.

## Ingestion pipeline (`ingest/`)

1. **Parse.** Docling converts the PDF: layout model, TableFormer for tables, figure images at 2×.
   The result is cached in `data/paper.docling.json`.
2. **Describe figures** (optional). `describe_figures.py` sends each of the 29 charts to
   Qwen3-VL-4B on vLLM and saves text descriptions to `data/paper.figures.json`.
3. **Chunk.** `HybridChunker` makes section-aware chunks of up to 512 tokens. References and
   acknowledgments are skipped. Chunk types: `text`, `table`, `figure`.
4. **Embed.** The embed service encodes each chunk as a passage (2048-d, Nemotron-3-Embed).
5. **Index.** Bulk-load into OpenSearch index `paper_chunks` (HNSW, cosine) and create the
   `hybrid-pipeline` search pipeline (min-max normalization, weights BM25 0.3 / k-NN 0.7).

## Query flow (`backend/`)

1. `POST /chat {session_id, message}` reaches FastAPI (`main.py`).
2. History for the session is loaded from Redis (`history.py`): only earlier questions and
   answers, last 5 pairs, 24 h TTL, so the 8K context never overflows.
3. **Retrieval always runs before the LLM** (`agent.py` → `search.py`):
   - Embed the question (`query:` prefix).
   - OpenSearch `hybrid` query: BM25 + k-NN, top 20 candidates. If the pipeline fails, a
     Python RRF fallback merges separate BM25 and k-NN results.
   - The Nemotron cross-encoder reranks the candidates and keeps the top 5. If reranking fails,
     the hybrid order is kept.
   - Follow-ups pool candidates from the new message and from "previous question + new message",
     then rerank against the new message.
4. The **Pydantic AI** agent injects the passages into the instructions for this turn and calls
   `nemotron-rag` (nemotron-3-nano 4B, 8K context, temperature 0.3, thinking off) on Ollama.
   The model may call the `search_paper` tool for more passages.
5. The answer, sources, token usage and latency go back to the UI and are logged as one row in
   PostgreSQL (`db.py`), which powers `/admin`.

## Design decisions

| Decision | Reason |
|---|---|
| Retrieve before every LLM call instead of relying on tool calls | The 4B model skipped the tool on follow-ups and invented numbers |
| Hybrid search + reranker | BM25 catches exact terms and numbers; vectors catch meaning; the cross-encoder fixes the final order |
| Dual-query pooling for follow-ups | Resolves "and by 2060?" without dragging in the old topic when the user changes subject |
| Passages injected as instructions, not history | Passages never pile up in Redis or the context window |
| Rules repeated after the passages | Small models follow the most recent text best |
| Reranker max length 256 tokens | Search time dropped from 6.6 s to 3.7 s with the same top results |
| Single origin through the Vite proxy | No CORS issues and one ngrok tunnel serves the whole app |

## Models

| Purpose | Model | Served by |
|---|---|---|
| Embeddings (2048-d) | `nvidia/Nemotron-3-Embed-1B-BF16` | embed service (sentence-transformers, MPS) |
| Reranker | `nvidia/llama-nemotron-rerank-1b-v2` | embed service (transformers, MPS) |
| Chat LLM | `nemotron-3-nano:4b` as `nemotron-rag` | Ollama |
| Vision (figures) | `mlx-community/Qwen3-VL-4B-Instruct-4bit` | vLLM (vllm-metal) |

## API

| Method | Path | Returns |
|---|---|---|
| `POST` | `/chat` | `{answer, sources[{section, page, text}], input_tokens, output_tokens, latency_ms}` |
| `GET` | `/admin/stats` | totals and averages: queries, sessions, latency, retrieval time, tokens |
| `GET` | `/admin/conversations?limit=50` | latest exchanges |
| `GET` | `/health` | backend, Redis and model status |

## Performance

About 12–15 s per answer, of which retrieval with reranking is 1.7–3.7 s. A typical answer uses
about 2.5K input tokens and 60 output tokens.
