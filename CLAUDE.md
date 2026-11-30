# CLAUDE.md — Survey-Paper RAG Agent (course project)

This file gives a Claude Code agent the context it needs to help build this project.
Read it fully before writing code. Keep the **Status** checkboxes in the plan up to date as work is finished.

---

## 1. The assignment (what is being graded)

Two-person team. Build an **agent that answers questions about one Q1-journal survey paper** (topic of our choice).

- **User UI:** a **conversation** (multi-turn chat with history). *(Decided.)*
- **`/admin` page:** statistics about conversations, e.g. input tokens / output tokens, the user's question and the model's answer, average execution time, etc.
- **Required stack (all 11 must appear somewhere, and the README must say where):**
  Redis · PostgreSQL · vLLM · Ollama · Docker · OpenSearch · React · Pydantic AI · Hugging Face · ngrok · Docling
- **Suggested models** (not mandatory; depends on hardware):
  - Embeddings: `nvidia/Nemotron-3-Embed-1B-BF16` (Hugging Face)
  - LLM: `nemotron-3-nano` (Ollama)
  - Vision: `Qwen/Qwen2.5-VL-7B-Instruct`
  - Reranker (optional): `nvidia/llama-nemotron-rerank-1b-v2`

**DEADLINE: TONIGHT (assumed ~23:59, America/Monterrey). Speed beats elegance.**
Prefer the simplest thing that works. A working chat + admin stats beats a half-finished perfect system.

---

## 2. Team & hardware constraints

- **Person A (Armando):** Apple Silicon Mac, **24 GB unified RAM**. Owns models, ingestion, agent, backend API.
- **Person B (teammate):** assumed no usable GPU. Owns React chat, `/admin` dashboard, Postgres schema + stats SQL.
- All models run on A's Mac.

### Mac-specific rules (important)
1. **Docker on macOS cannot use the Metal GPU.** Containers run in a Linux VM. So **model servers always run natively** on macOS (Ollama, vLLM/vllm-metal, the embedding/rerank service). Never put them in Docker.
2. Containers reach native services through **`host.docker.internal`** (e.g. `http://host.docker.internal:11434`).
3. **vLLM on Mac = `vllm-metal`** (official plugin, MLX/Metal backend, installable with Homebrew or its install script). It expects **MLX-format models from `mlx-community` on Hugging Face**, and its multimodal support is limited — check its supported-models page before relying on a model.
4. Memory budget is tight (~12–14 GB free for models). Do **not** keep the vision model loaded during Q&A.

### Memory settings
- Docker Desktop → Resources → limit VM memory to ~6 GB.
- OpenSearch: `OPENSEARCH_JAVA_OPTS=-Xms1g -Xmx1g`, single node.
- Ollama: keep context around 8K (`num_ctx`); large contexts inflate KV cache.

---

## 3. Development approach

- **Our own code runs natively first** (FastAPI, ingestion script, React with `npm run dev`) for easy debugging: breakpoints, `--reload`, readable tracebacks.
- **Databases run in Docker from day one** (Postgres, Redis, OpenSearch) — stock images, no Dockerfiles needed.
- **Dockerize our own code last** (Phase 6). To make that painless:
  - **Every URL / credential comes from environment variables** (`.env`). No hard-coded `localhost`.
  - Pin dependencies (`requirements.txt` or `uv`).
  - No absolute paths like `/Users/...`; paths are relative or configurable.

---

## 4. Architecture

```
PDF ─► Docling ─► chunks ─► embed service (Nemotron-3-Embed, native, MPS) ─► OpenSearch (BM25 + k-NN)
          │
          └─ figures ─► Qwen2.5-VL on vllm-metal (native) ─► figure descriptions ─► extra chunks

React (Vite) ─► ngrok ─► FastAPI backend ─► Pydantic AI Agent
                              │                 ├─ tool: search_paper(query) ─► OpenSearch (hybrid) ─► [reranker, optional]
                              │                 └─ LLM: nemotron-3-nano:4b on Ollama (native, OpenAI-compatible /v1)
                              ├─► Redis      : per-session chat history (+ optional answer cache)
                              └─► PostgreSQL : one row per exchange (question, answer, tokens, latency) → /admin

Docker Compose: postgres, redis, opensearch (+ backend, frontend in Phase 6)
Native on macOS: ollama, vllm-metal, embed/rerank service
```

### Where each required tool is used (keep this table accurate for the README)
| Tool | Role |
|---|---|
| Docling | PDF → structured doc → `HybridChunker` chunks; table extraction; figure extraction |
| Hugging Face | Source of model weights (Nemotron embedder, Nemotron reranker, Qwen3-VL MLX, Docling layout/table models) |
| OpenSearch | Hybrid retrieval: BM25 over `text` + k-NN over `embedding` (normalization search pipeline), then reranked by the Nemotron reranker |
| Pydantic AI | Agent framework; tool calling; `result.usage()` for token stats |
| Ollama | Serves the chat LLM `nemotron-3-nano:4b` |
| vLLM | `vllm-metal` serves Qwen3-VL-4B (MLX 4-bit) for figure descriptions at ingestion time (`scripts/serve_vllm.sh`, `ingest/describe_figures.py`) |
| Redis | Session message history for multi-turn chat |
| PostgreSQL | Persistent log of every exchange; source of `/admin` stats |
| React | Chat page `/` and admin page `/admin` |
| Docker | Compose for databases (+ app containers in Phase 6) |
| ngrok | Public HTTPS URL for the demo |

---

## 5. Repo layout (target)

```
/
├── CLAUDE.md
├── README.md
├── docker-compose.yml
├── .env.example          # all config keys, no secrets
├── data/                 # the survey PDF (paper.pdf)
├── ingest/
│   └── ingest.py         # Docling → chunks → embeddings → OpenSearch
├── embed_service/
│   └── main.py           # native FastAPI: POST /embed, POST /rerank (MPS)
├── backend/
│   ├── main.py           # FastAPI app: /chat, /admin/*
│   ├── agent.py          # Pydantic AI agent + search_paper tool
│   ├── search.py         # OpenSearch hybrid query
│   ├── history.py        # Redis session history
│   ├── db.py             # Postgres connection + logging
│   └── requirements.txt
└── frontend/             # Vite + React
    └── src/ (pages: Chat, Admin)
```

---

## 6. Configuration (`.env`)

```
OPENSEARCH_URL=http://localhost:9200
OPENSEARCH_INDEX=paper_chunks
REDIS_URL=redis://localhost:6379/0
DATABASE_URL=postgresql://rag:rag@localhost:5432/rag
OLLAMA_BASE_URL=http://localhost:11434/v1
LLM_MODEL=nemotron-3-nano:4b
EMBED_URL=http://localhost:8001
VLLM_BASE_URL=http://localhost:8000/v1
PDF_PATH=data/paper.pdf
```
In Phase 6 (backend inside Docker): databases become service names (`opensearch`, `redis`, `postgres`) and native services become `host.docker.internal`.

---

## 7. Contracts (agreed between A and B — do not change without telling both)

### API
- `POST /chat`
  - request: `{ "session_id": "string", "message": "string" }`
  - response: `{ "answer": "string", "sources": [{ "section": "string", "page": int, "text": "string" }], "input_tokens": int, "output_tokens": int, "latency_ms": int }`
- `GET /admin/stats` → `{ "total_queries": int, "total_sessions": int, "avg_latency_ms": float, "avg_input_tokens": float, "avg_output_tokens": float, "total_input_tokens": int, "total_output_tokens": int }`
- `GET /admin/conversations?limit=50` → list of `{ "id", "session_id", "created_at", "question", "answer", "input_tokens", "output_tokens", "latency_ms" }`
- CORS enabled for the Vite dev server (`http://localhost:5173`).

### Postgres
```sql
CREATE TABLE IF NOT EXISTS messages (
  id            SERIAL PRIMARY KEY,
  session_id    TEXT        NOT NULL,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
  question      TEXT        NOT NULL,
  answer        TEXT        NOT NULL,
  input_tokens  INT,
  output_tokens INT,
  latency_ms    INT,          -- total time of agent.run()
  model         TEXT,
  sources       JSONB         -- retrieved chunks shown to the user
);
```
Optional extra columns if time: `retrieval_ms`, `generation_ms` (nicer admin dashboard).

### OpenSearch index `paper_chunks`
- `text`: `text` (BM25)
- `embedding`: `knn_vector`, **dimension 2048**, HNSW, cosine similarity
- `section`: `keyword`, `page`: `integer`, `chunk_type`: `keyword` (`text` | `table` | `figure`)
- Index setting `index.knn: true`.

---

## 8. Technical notes / gotchas

- **Embedding prefixes (Nemotron-3-Embed):** documents are embedded as `"passage: " + text`, queries as `"query: " + text`. Forgetting this silently hurts retrieval.
- Embedder loads with `sentence_transformers.SentenceTransformer("nvidia/Nemotron-3-Embed-1B-BF16", device="mps")`. If memory is tight, the `mlx-community` 8-bit conversion exists.
- **Hybrid search:** OpenSearch's `hybrid` query needs a **search pipeline with a `normalization-processor`** (OpenSearch ≥ 2.10). **Fallback if that fights us:** run a BM25 query and a k-NN query separately and merge them in Python with Reciprocal Rank Fusion (RRF). Fine for one paper.
- **OpenSearch in Docker (dev):** `discovery.type=single-node`, `DISABLE_SECURITY_PLUGIN=true`, and set `OPENSEARCH_INITIAL_ADMIN_PASSWORD` anyway (recent images require it).
- **Pydantic AI + Ollama:** use `OpenAIChatModel(LLM_MODEL, provider=OpenAIProvider(base_url=OLLAMA_BASE_URL, api_key="ollama"))`. Register the retrieval tool with `@agent.tool_plain`.
- **Token stats:** after `result = await agent.run(...)`, `result.usage()` gives `input_tokens` / `output_tokens`. Time `agent.run()` with `time.perf_counter()` for latency.
- **Multi-turn history in Redis:** pass `message_history=` to `agent.run()`. Serialize with `result.all_messages_json()` and load with `pydantic_ai.messages.ModelMessagesTypeAdapter.validate_json(...)`. Key: `chat:{session_id}`, set a TTL (e.g. 24 h).
- **Returning sources:** have the tool store the chunks it retrieved (e.g. in a list on the deps object / context) so `/chat` can return them and log them.
- **System prompt:** answer only from retrieved chunks; if the answer isn't in the paper, say so; cite section names. Answer in the language the user asked in.
- Pydantic AI APIs change between versions — check the installed version's docs if a name doesn't exist (e.g. `result.output` vs older `result.data`).

---

## 9. Step-by-step plan (timeboxed — cut, don't stall)

If a step blows its timebox, apply the cut list (section 10) and move on.

### Phase 0 · 16:50–17:15 · Decisions (A + B)
- [x] Pick the Q1 survey paper → "2025 Alzheimer's disease facts and figures" (Alzheimer's & Dementia, DOI 10.1002/alz.70235, 119 pages). Saved as `data/paper.pdf`.
- [x] Create project layout, `.env.example`, this file. (No git for now — decided to skip until later.)
- [x] Section 7 contracts accepted as written.

### Phase 1 · 17:15–18:00 · Infrastructure (A)
- [x] `docker-compose.yml` with `postgres`, `redis`, `opensearch` (+ named volumes). `docker compose up -d`; check each responds.
- [x] Native: `ollama pull nemotron-3-nano:4b`; `curl` `/v1/chat/completions` works. (Note: it is a reasoning model — replies include a `reasoning` field, which counts toward output tokens.)
- [x] Native: `embed_service/main.py` with `POST /embed {texts, kind: "query"|"passage"}` → vectors (MPS). Test with one string; vector length is 2048. (Verified on MPS; prefixes added by `encode_query`/`encode_document`. Download weights with `HF_HUB_DISABLE_XET=1` if Xet stalls.)

### Phase 2 · 18:00–19:00 · Ingestion (A)
- [x] `ingest/ingest.py`: Docling convert → `HybridChunker` → keep section heading + page per chunk → embed with `passage:` → bulk index into OpenSearch (create index with mapping if missing; recreate on `--reset`).
- [x] `backend/search.py`: hybrid search (pipeline, or RRF fallback) returning top-k chunks. (Uses `hybrid-pipeline`, weights BM25 0.3 / k-NN 0.7; RRF only on failure.)
- [x] Sanity check: a test question returns relevant chunks. Figures are skipped until Phase 5. (364 chunks, 90 tables; Docling 131 s, embedding 114 s; Docling output cached in `data/paper.docling.json` incl. figure images.)

### Phase 3 · 19:00–20:30 · Agent + API (A)
- [x] `backend/agent.py`: Pydantic AI agent on Ollama + `search_paper(query)` tool. (Retrieval runs BEFORE the model every turn — query = previous question + message — and passages go in via `@agent.instructions`; the 4B model skipped the tool on follow-ups and hallucinated. Tool kept for extra searches. Thinking off via `reasoning_effort: none`.)
- [x] `backend/history.py`: Redis load/save of message history per session. (`compact()` keeps only questions + text answers, last 10 messages, so the 8K context never overflows.)
- [x] `backend/db.py`: create table on startup; insert one row per exchange. (Extra column `retrieval_ms`; `/admin/stats` also returns `avg_retrieval_ms`.)
- [x] `backend/main.py`: `/chat`, `/admin/stats`, `/admin/conversations`, CORS. Run: `uv run uvicorn backend.main:app --port 8080 --reload`.
- [x] Done when a 3-turn conversation via `curl` works and rows appear in Postgres. (~7–9 s/turn, ~2.3K input / ~40 output tokens. Known limit: 4B model occasionally simplifies facts, e.g. "Medicare" for "Medicare and Medicaid"; `LLM_THINKING=true` may help at a latency cost.)

### Phase 3B · 17:15–20:30 · Frontend (B, in parallel)
- [x] Vite + React. Chat page: message list, input, sources under each answer. (Skipped the mock — wired straight to the real API. Run: `npm --prefix frontend run dev` → http://localhost:5173)
- [x] `/admin` page: stat cards (total queries, avg latency, avg input/output tokens) + table of question/answer/tokens/latency. Chart only if time. (No chart; click a row to expand the full answer.)
- [x] Stats SQL queries for `/admin/stats`. (In `backend/db.py`.)
- [x] Session id: generate once per browser tab (`crypto.randomUUID()`), "New chat" button resets it. (Stored in `sessionStorage`.)

### Phase 4 · 20:30–21:15 · Integration (A + B)
- [x] Replace mock with real API. (Vite proxies `/api/*` → backend `BACKEND_URL` (default http://localhost:8080), stripping `/api`; `allowedHosts: true` for ngrok.)
- [x] Ask ~10 real questions about the paper; fix what breaks. (10/10 correct after fix + 3 broad questions OK. Fixed: no citations and answering out-of-scope questions from general knowledge → added a rules REMINDER after the passages in `agent.py`. ~5–10 s/answer; long list answers ~15 s.)
- [x] 🚩 **Checkpoint: commit a submittable version.** (No git: zip in `backups/checkpoint-phase4-1833.zip`, excludes .venv/node_modules/.env.)

### Phase 5 · 21:15–22:00 · vLLM + extras (A, strict timebox)
- [x] Install `vllm-metal`; serve a 4-bit MLX Qwen2.5-VL from `mlx-community` (verify the exact repo name and that vllm-metal supports it). (Qwen2.5-VL is NOT in vllm-metal's supported list → used its successor `mlx-community/Qwen3-VL-4B-Instruct-4bit`. vllm-metal 0.34 via Homebrew; run `scripts/serve_vllm.sh`.)
- [x] In ingestion: send Docling-extracted figure images to the vLLM OpenAI endpoint for a description; index them as `chunk_type=figure`. Re-run ingestion; then stop vLLM to free memory.
- [x] If vllm-metal fights for >30 min: stop, document the attempt and blocker in README. (Did not fight: 29 figures described in ~5 min, `data/paper.figures.json`; index now 393 chunks incl. 29 `figure`. Verified: Figure 6 answer 19.5% matches the chart exactly.)
- [x] Reranker (`llama-nemotron-rerank-1b-v2`, `POST /rerank` in embed service, `trust_remote_code=True`): retrieve top-20, keep top-5. Only if time. (Loads fine on transformers 5.24; fails safe (503 → hybrid order). `RERANK_MAX_LEN=256` → ~3.7 s/search vs 6.6 s at 512, same top results. Fixes "What does Figure 6 show?" and surfaces Table 16 for Medicaid. Answers now ~13–14 s. Turn off with `RERANK=false`.)

### Phase 6 · 22:00–22:45 · Docker + ngrok (A + B)
- [x] Dockerfiles for backend and frontend; add to compose; env vars switch to service names / `host.docker.internal`. (Behind compose profile `app`: `docker compose --profile app up -d --build` → frontend http://localhost:3000, backend http://localhost:8081. Backend image uses slim `backend/requirements.txt` (no torch). Frontend = `vite build` + `vite preview` with the same /api proxy. Verified a chat end-to-end in Docker.)
- [x] Frontend proxies `/api` → backend so **one ngrok tunnel** serves everything; `ngrok http <frontend-port>`. (`ngrok http 3000` → https://crawlers-hamburger-echo.ngrok-free.dev ; free tier shows a one-time "Visit Site" warning page. Chat verified over the public URL.)
- [x] If app dockerization breaks: ship with databases in Docker and app native. (Not needed — dockerization worked.)

### Phase 7 · 22:45–23:30 · Submission
- [x] README: architecture diagram, how to run, stack-usage table (section 4), what was cut and why. (Mermaid diagram, native + Docker run steps, 11-tool table, models, evaluation, changes vs plan, limitations.)
- [ ] Screenshots of chat and `/admin`; ngrok URL. Submit. (Screenshots in `docs/screenshots/`, URL in README; final zip in `backups/`. SUBMITTING is up to Armando.)

---

## 10. Cut list (in this order if behind)
1. Reranker
2. Charts on `/admin` (keep cards + table)
3. Dockerizing our own app code (keep databases in Docker)
4. Qwen-VL figure descriptions

**Never cut:** the working multi-turn chat and the `/admin` stats.

---

## 11. How to work with Armando (instructions for the agent)

- **Explain every new piece of code right where it appears.** Never introduce syntax, libraries, or patterns without explaining them in place (a short comment or a sentence right next to the snippet).
- **When debugging, explain the bug in terms of his existing code and make minimal changes.** Don't rewrite files wholesale.
- He knows Python, SQL (incl. PostgreSQL), JavaScript, HTML/CSS, a little TypeScript. Frontend is **JavaScript** (not TypeScript) unless asked.
- Before big changes, say in one line what you're about to do. Keep `.env.example` and this plan's checkboxes in sync with reality.
- Time is the constraint: propose the simplest working option first; mention the "better" option in one line if relevant.

---

## 12. Open questions / assumptions
- Deadline confirmed: 23:59 tonight.
- **No Person B.** Armando + Claude do everything, sequentially: all of Person A's work (models, ingestion, RAG, agent, API) first, then a basic React frontend (chat + `/admin`). Phase 3B runs after Phase 3, not in parallel.
- No git until later (time constraint).
- Chat model: **`nemotron-rag`** = `nemotron-3-nano:4b` + `num_ctx 8192`, temperature 0.3 (`ollama create nemotron-rag -f ollama/Modelfile`); Ollama defaulted to 4096 context.
- Python tooling: **uv** (pin Python 3.12 for ML-library compatibility; `uv add` / `uv run`; `uv.lock` is the pin file).
- Paper chosen: 2025 Alzheimer's disease facts and figures (119 pages, many tables/figures → Docling ingestion may take several minutes).
