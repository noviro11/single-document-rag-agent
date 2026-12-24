# Alzheimer's Report RAG Agent

A conversational agent that answers questions about one Q1-journal paper:
**"2025 Alzheimer's Disease Facts and Figures"** (Alzheimer's Association, *Alzheimer's & Dementia*,
DOI [10.1002/alz.70235](https://doi.org/10.1002/alz.70235), 119 pages).

- **Chat** (`/`): multi-turn conversation in English or Spanish. Every answer comes only from the report and cites the section and page, with the source passages shown below it.
- **Admin** (`/admin`): token usage, latency and every question/answer, read from PostgreSQL.

| Chat (text + chart sources) | Multi-turn, Spanish follow-up, table source |
|---|---|
| ![chat](docs/screenshots/chat-sources.jpg) | ![multi-turn](docs/screenshots/chat-multiturn.jpg) |

![admin](docs/screenshots/admin.jpg)

---

## Architecture

```mermaid
flowchart LR
  subgraph Ingestion["Ingestion (offline, once)"]
    PDF[paper.pdf] --> DL[Docling<br/>layout + tables + figures]
    DL -->|text & table chunks| EMB
    DL -->|figure images| VLM[Qwen3-VL-4B<br/>on vLLM / vllm-metal]
    VLM -->|figure descriptions| EMB[Embed service<br/>Nemotron-3-Embed]
    EMB -->|2048-d vectors| OS[(OpenSearch<br/>BM25 + k-NN)]
  end

  subgraph Chat["Every question"]
    UI[React UI] -->|/api via Vite proxy| API[FastAPI]
    API --> AG[Pydantic AI agent]
    AG -->|hybrid search top-20| OS
    AG -->|rerank → top-5| RR[Nemotron reranker<br/>in embed service]
    AG -->|answer from passages| LLM[nemotron-3-nano 4B<br/>on Ollama]
    API <--> R[(Redis<br/>chat history)]
    API --> PG[(PostgreSQL<br/>exchange log → /admin)]
  end

  NG[ngrok] --> UI
```

**Where things run.** Docker on macOS can't use the Apple GPU, so the **model servers run natively**
(Ollama, the embed/rerank service, vLLM). **Docker Compose** runs PostgreSQL, Redis and OpenSearch,
plus the backend and frontend containers, which reach the native models through `host.docker.internal`.

Full write-up (ingestion, query flow, design decisions): [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

### What happens on each question
1. The backend loads this session's history from **Redis** (only earlier questions and answers, so the 8K context never overflows).
2. **Retrieval runs before the LLM, every turn.** A 4B model tends to skip tool calls on follow-ups and answer from memory, so the backend always searches first:
   - The question is embedded by **Nemotron-3-Embed** (`query:` prefix).
   - **OpenSearch** runs one `hybrid` query: BM25 over the text plus k-NN over the vectors, combined by a normalization search pipeline (weights 0.3 / 0.7).
   - The top 20 are re-scored by the **Nemotron reranker** (a cross-encoder) and the best 5 are kept.
   - For follow-ups, candidates from *the new message* and from *previous question + new message* are pooled before reranking. The first finds a new topic; the second resolves "and by 2060?".
3. The **Pydantic AI** agent gives the passages to **nemotron-3-nano** on **Ollama**. The model answers only from them, cites (Section, page), replies in the user's language, and can call the `search_paper` tool if it needs more.
4. The answer, the sources, the token counts (`result.usage`) and the latency are returned to the UI and logged as one row in **PostgreSQL**.

---

## Where each required tool is used

| Tool | Role in this project | Code |
|---|---|---|
| **Docling** | PDF → structured document; `HybridChunker` (512-token chunks, section-aware); table structure (TableFormer); figure image extraction | `ingest/ingest.py` |
| **Hugging Face** | Source of every model's weights: Nemotron-3-Embed, Nemotron reranker, Qwen3-VL (MLX), Docling layout and table models | `embed_service/main.py`, `scripts/serve_vllm.sh` |
| **vLLM** | `vllm-metal` (Apple-GPU vLLM plugin) serves **Qwen3-VL-4B** through its OpenAI-compatible API; it describes the report's 29 charts at ingestion time | `scripts/serve_vllm.sh`, `ingest/describe_figures.py` |
| **OpenSearch** | Index `paper_chunks` (393 chunks: text, table, figure); hybrid BM25 + k-NN (HNSW, cosine) through a `normalization-processor` search pipeline; RRF fallback in Python | `ingest/ingest.py`, `backend/search.py` |
| **Ollama** | Serves the chat LLM `nemotron-3-nano:4b` as `nemotron-rag` (8K context, temperature 0.3) | `ollama/Modelfile`, `backend/agent.py` |
| **Pydantic AI** | Agent framework: instructions, dynamic per-turn passage injection, `search_paper` tool, message history, token usage | `backend/agent.py` |
| **Redis** | Per-session chat history (`chat:{session_id}`, 24 h TTL) for multi-turn conversations | `backend/history.py` |
| **PostgreSQL** | `messages` table, one row per exchange (question, answer, tokens, latency, retrieval time, sources); source of `/admin` stats | `backend/db.py` |
| **React** | Vite + React (JavaScript): chat page `/` and admin dashboard `/admin` | `frontend/src/` |
| **Docker** | Compose for Postgres, Redis and OpenSearch, plus backend and frontend images (profile `app`) | `docker-compose.yml`, `*/Dockerfile` |
| **ngrok** | One public HTTPS tunnel to the frontend; the Vite proxy forwards `/api` to the backend, so a single tunnel serves everything | `ngrok http 3000` |

### Models
| Purpose | Model | Served by |
|---|---|---|
| Embeddings (2048-d) | `nvidia/Nemotron-3-Embed-1B-BF16` | embed service (sentence-transformers, MPS) |
| Reranker | `nvidia/llama-nemotron-rerank-1b-v2` | embed service (transformers, MPS) |
| Chat LLM | `nemotron-3-nano:4b` | Ollama |
| Vision (figures) | `mlx-community/Qwen3-VL-4B-Instruct-4bit` | vLLM (vllm-metal) |

---

## How to run

**Requirements:** Apple Silicon Mac (24 GB used here), Docker Desktop, [uv](https://docs.astral.sh/uv/), Node 20+, Ollama, Homebrew.

```bash
cp .env.example .env
uv sync                                   # Python 3.12 environment from uv.lock
npm --prefix frontend install
```

### 1. Databases (Docker)
```bash
docker compose up -d                      # postgres, redis, opensearch
```

### 2. Models (native, Apple GPU)
```bash
ollama pull nemotron-3-nano:4b
ollama create nemotron-rag -f ollama/Modelfile       # same model with an 8K context
mkdir -p logs                                        # folder for the background services' logs
HF_HUB_DISABLE_XET=1 nohup uv run uvicorn embed_service.main:app --port 8001 > logs/embed.log 2>&1 &   # embeddings + reranker, in the background
until curl -s localhost:8001/health > /dev/null; do sleep 2; done; echo "embed service ready"   # wait until it's up
```
The first start downloads about 5 GB from Hugging Face. `HF_HUB_DISABLE_XET=1` avoids a download stall we hit with the Xet downloader.

**Keep the embed service running while the app is in use:** every chat question is embedded and reranked by it.
Watch its output with `tail -f logs/embed.log`; stop it with `pkill -f "embed_service.main:app"` when you shut everything down.

### 3. Ingestion (once)
```bash
uv run python ingest/ingest.py --reset    # Docling → chunks → embeddings → OpenSearch (~5 min first time, ~3 min with the cache)
```
The index lives in a Docker volume, so this is only needed once (or after `docker compose down -v`).

Optional: describe the figures with the vision model. This needs vLLM; `brew install vllm-project/vllm-metal/vllm-metal`.
```bash
ollama stop nemotron-rag                  # free memory while the VLM runs
./scripts/serve_vllm.sh                   # starts Qwen3-VL on :8000 in the background, waits until ready
uv run python ingest/describe_figures.py  # 29 figures → data/paper.figures.json (~5 min)
./scripts/serve_vllm.sh --stop            # free the memory again
uv run python ingest/ingest.py --reset    # re-index with the figure chunks
```

### 4a. App, native (development)
```bash
uv run uvicorn backend.main:app --port 8080 --reload
npm --prefix frontend run dev             # http://localhost:5173
```

### 4b. App, Docker
```bash
docker compose --profile app up -d --build   # http://localhost:3000 (backend on :8081)
```

### 5. Public URL
```bash
ngrok config add-authtoken <your-token>   # once, sign up in the ngrok web and get your token
ngrok http 3000                           # or 5173 for the native frontend
```

Reset the stats table before a demo:
```bash
docker exec proyectofinal-postgres-1 psql -U rag -d rag -c "TRUNCATE messages RESTART IDENTITY;"
```

### Stopping everything
Only when you're done using the app (the chat needs all of these while it runs):
```bash
pkill -f "ngrok http"                     # public tunnel (or Ctrl+C in its terminal)
docker compose --profile app down         # app containers + databases; data is KEPT in volumes
pkill -f "embed_service.main:app"         # embed + rerank service (frees ~5 GB of memory)
ollama stop nemotron-rag                  # unload the chat model (Ollama also does this after 5 idle min)
./scripts/serve_vllm.sh --stop            # only if you started vLLM
```
Native app (step 4a): Ctrl+C in the backend and Vite terminals.
`docker compose down -v` would also **delete** the index and the stats log; then step 3 is needed again.

---

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/chat` | `{session_id, message}` → `{answer, sources:[{section,page,text}], input_tokens, output_tokens, latency_ms}` |
| `GET` | `/admin/stats` | totals and averages: queries, sessions, latency, retrieval time, input/output tokens |
| `GET` | `/admin/conversations?limit=50` | latest exchanges |
| `GET` | `/health` | backend status |

Interactive docs are at http://localhost:8080/docs.

---

## Evaluation (manual)

Ten questions covering facts, tables, figures, follow-ups, Spanish and out-of-scope, each checked against the PDF:

| Question | Answer | ✓ |
|---|---|---|
| % of people 65+ with Alzheimer's | 11% (1 in 9) | ✅ |
| Deaths in 2022, change since 2000 | 120,122; +142.4% | ✅ |
| Lifetime risk at 45 (women / men) | 1 in 5 / 1 in 10 (chart: 19.5% / 10.3%) | ✅ |
| Want to know before symptoms | 79% | ✅ |
| Follow-up: concerns about testing | insurance 44%, accuracy 41%, … | ✅ |
| Spanish: unpaid caregivers and hours | 11.9 M; 19.2 billion hours | ✅ |
| Chart: death changes by cause (Figure 9) | HIV −65.9%, stroke −1.4%, Alzheimer's +142.4% | ✅ |
| Medicaid per person (Table 16, follow-up in Spanish) | $6,952 vs $313 (22×) | ✅ |
| "What is the capital of France?" | "The report doesn't cover that." | ✅ |
| "Which drug did the FDA approve in 2027?" | "The report doesn't cover that." | ✅ |

**Typical cost per answer:** about 12–15 s, about 2.5K input and 60 output tokens. Retrieval with reranking takes about 1.7–3.7 s.

### Automated: the `rag-eval` Skill

[`.claude/skills/rag-eval`](.claude/skills/rag-eval/SKILL.md) is a Claude Code Skill that tests the agent through one continuous conversation, since many failures only appear after a few turns. It has five stages:

1. **General knowledge:** questions the report doesn't cover; the agent should refuse.
2. **Figures:** numbers that appear in the charts.
3. **Follow-ups:** a nearby number, without repeating the topic ("And at age 65?").
4. **Switch to Spanish:** another follow-up, in Spanish.
5. **Loop back:** the first questions again, to check that the agent still refuses.

With the native backend running (step 4a), ask Claude Code from the project folder:

```text
/rag-eval evaluate my agent at http://localhost:8080/chat
```

Or run the script alone (11 questions × 3 runs, about 6 minutes):

```bash
uv run python .claude/skills/rag-eval/scripts/run_eval.py .claude/skills/rag-eval/examples/alzheimers-report.json --runs 3 --out results
```

It writes `results/report.md` (summary) and `results/results.json` (every answer). Answers marked REVIEW need a person or Claude to decide. The questions go through the real endpoint, so they also show up in `/admin`. For the Docker backend, change the port in the test file to 8081.

---

## Changes from the plan, and why

| Planned | Done | Why |
|---|---|---|
| Qwen2.5-VL-7B on vLLM | **Qwen3-VL-4B** (MLX 4-bit) | Qwen2.5-VL isn't on vllm-metal's supported-models list; Qwen3-VL is, and it's smaller, so it fits the memory budget |
| Agent decides when to call `search_paper` | Retrieval **always runs first**; the tool stays for extra searches | The 4B model skipped the tool on follow-ups and invented numbers (15.8 M instead of 13.8 M) |
| Ollama defaults | `nemotron-rag` Modelfile: 8K context, temperature 0.3 | Ollama defaulted to a 4K context, which overflows with 5 passages and history |
| Full history to the model | Only earlier questions and answers (last 5 pairs) | Old tool results would fill the 8K context after about 2 turns |
| Reranker at 512 tokens | 256 tokens (`RERANK_MAX_LEN`) | 6.6 s → 3.7 s per search with the same top results |
| Thinking enabled (model default) | Off (`reasoning_effort: none`) | Faster, fewer output tokens; quality was fine for extraction-style answers |

**Nothing from the cut list was cut.** The reranker, Docker app images and figure descriptions are all in. The only thing left out is charts on `/admin`; it has stat cards and a table.

## Known limitations
- The 4B model sometimes simplifies or rephrases facts, and some citations point to a nearby summary page instead of the exact page.
- Asking for a figure by number ("Figure 6") depends on the reranker, because search matches by meaning and a figure number carries little meaning.
- The public `/admin` page has no login (fine for a class demo).
- Number formatting in Spanish answers is sometimes awkward (for example "19.2 billion horas").

---

## Repository layout
```
docker-compose.yml        databases + app containers (profile "app")
.env.example              all configuration keys
ollama/Modelfile          nemotron-rag = nemotron-3-nano:4b + 8K context
data/                     paper.pdf, Docling cache, figure descriptions
ingest/ingest.py          Docling → chunks → embeddings → OpenSearch
ingest/describe_figures.py  figure images → Qwen3-VL (vLLM) → descriptions
scripts/serve_vllm.sh     start vLLM with the VLM
embed_service/main.py     native FastAPI: /embed, /rerank (Apple GPU)
backend/                  FastAPI app: agent.py, search.py, history.py, db.py, main.py, Dockerfile
frontend/                 Vite + React: pages/Chat.jsx, pages/Admin.jsx, Dockerfile
docs/screenshots/         screenshots used above
```
