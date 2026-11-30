"""FastAPI backend: /chat (the agent) and /admin/* (stats from Postgres).

Run from the project root (embed service, Ollama and the Docker databases must be up):
    uv run uvicorn backend.main:app --port 8080 --reload
(--reload restarts the server when a file changes; interactive docs at http://localhost:8080/docs)
"""

import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend import db, history
from backend.agent import LLM_MODEL, run_agent

load_dotenv()

# Comma-separated list in .env; the Vite dev server runs on 5173.
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")


# lifespan = code that runs once at startup (before `yield`) and once at shutdown (after it).
@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()   # opens the Postgres pool and creates the table if needed
    yield
    db.close_db()


app = FastAPI(title="Alzheimer's report RAG agent", lifespan=lifespan)

# CORS: browsers block JS on one origin (localhost:5173) from calling another (localhost:8080)
# unless the server says it's allowed. This middleware adds those "allowed" headers.
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- request/response schemas (section 7 contract). FastAPI validates input against
# ---- these and rejects bad requests with a 422 error automatically.
class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1)
    message: str = Field(min_length=1)


class Source(BaseModel):
    section: str
    page: int
    text: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    input_tokens: int
    output_tokens: int
    latency_ms: int


@app.get("/health")
async def health():
    return {"status": "ok", "redis": await history.ping(), "model": LLM_MODEL}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    past = await history.load_history(req.session_id)
    try:
        reply = await run_agent(req.message, past)
    except Exception as e:  # Ollama down, model error, etc. -> clear 502 instead of a crash
        raise HTTPException(status_code=502, detail=f"Agent failed: {e!r}")

    await history.save_history(req.session_id, reply.all_messages_json)
    db.log_exchange(
        session_id=req.session_id, question=req.message, answer=reply.answer,
        input_tokens=reply.input_tokens, output_tokens=reply.output_tokens,
        latency_ms=reply.latency_ms, model=LLM_MODEL, sources=reply.sources,
        retrieval_ms=reply.retrieval_ms,
    )
    return ChatResponse(
        answer=reply.answer, sources=reply.sources, input_tokens=reply.input_tokens,
        output_tokens=reply.output_tokens, latency_ms=reply.latency_ms,
    )


# Plain `def` (not async): db.* is synchronous, so FastAPI runs these in a worker thread.
@app.get("/admin/stats")
def admin_stats():
    return db.get_stats()


@app.get("/admin/conversations")
def admin_conversations(limit: int = Query(50, ge=1, le=500)):  # ?limit=50, must be 1..500
    return db.get_conversations(limit)
