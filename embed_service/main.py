"""Embedding service — runs NATIVELY on macOS (not in Docker) so it can use the Metal GPU.

Endpoint:
    POST /embed   {"texts": ["..."], "kind": "query" | "passage"}  ->  {"vectors": [[...2048 floats...]], "dim": 2048}
    GET  /health  -> {"status": "ok", "device": "mps"}

Run it (from the project root):
    uv run uvicorn embed_service.main:app --port 8001
(`uv run` runs the command inside the project's virtualenv without activating it;
 `embed_service.main:app` = "the variable `app` in the module embed_service/main.py".)

    POST /rerank  {"query": "...", "passages": ["...", ...]}  ->  {"scores": [...]}  (optional reranker)
"""

import os
from typing import Literal  # Literal["a", "b"] = a type that only allows those exact strings

import torch
from dotenv import load_dotenv  # reads KEY=value lines from .env into os.environ
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel  # Pydantic models = request/response schemas that FastAPI validates for us
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_ID = os.getenv("EMBED_MODEL", "nvidia/Nemotron-3-Embed-1B-BF16")

# "mps" = Apple's Metal GPU backend in PyTorch. Fall back to CPU if it's unavailable.
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# Loaded ONCE when the server starts (first run downloads the weights from Hugging Face
# into ~/.cache/huggingface, a few GB). Every request reuses this same object.
model = SentenceTransformer(
    MODEL_ID,
    device=DEVICE,
    model_kwargs={
        "dtype": torch.bfloat16,       # half-size weights -> about half the memory of float32
        "attn_implementation": "sdpa",  # PyTorch's built-in attention; the model card's default
                                       # (flash_attention_2) only exists on NVIDIA GPUs
    },
)
# The model accepts up to 32K tokens, but long inputs use a lot of memory.
# Our chunks are ~512 tokens, so 2048 is plenty.
model.max_seq_length = 2048

# ---------------------------------------------------------------- reranker (Phase 5, optional)
# A reranker ("cross-encoder") reads the question and ONE passage together and outputs a
# relevance score. That's more accurate than comparing two separately-made vectors, but too
# slow to run on all 393 chunks, so we only rerank the top ~20 that hybrid search found.
RERANK_MODEL_ID = os.getenv("RERANK_MODEL", "nvidia/llama-nemotron-rerank-1b-v2")
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "true").lower() == "true"
# Tokens of (question + passage) the reranker reads. Cost grows with this; the model card
# uses 512. Lower = faster, at the risk of missing evidence at the end of long chunks.
RERANK_MAX_LEN = int(os.getenv("RERANK_MAX_LEN", "256"))
rerank_model = rerank_tokenizer = None
rerank_error = "disabled by RERANK_ENABLED=false"

if RERANK_ENABLED:
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        # trust_remote_code=True: this model ships its own Python file (a bidirectional Llama),
        # which transformers downloads and runs. Only do this for repos you trust (NVIDIA here).
        rerank_tokenizer = AutoTokenizer.from_pretrained(
            RERANK_MODEL_ID, trust_remote_code=True, padding_side="left")
        if rerank_tokenizer.pad_token is None:
            rerank_tokenizer.pad_token = rerank_tokenizer.eos_token
        # float16 vs bfloat16: same size; float16 is often faster on Apple GPUs (MPS).
        dtype = torch.float16 if os.getenv("RERANK_DTYPE", "float16") == "float16" else torch.bfloat16
        rerank_model = AutoModelForSequenceClassification.from_pretrained(
            RERANK_MODEL_ID, trust_remote_code=True, dtype=dtype).eval().to(DEVICE)
        if rerank_model.config.pad_token_id is None:
            rerank_model.config.pad_token_id = rerank_tokenizer.eos_token_id
        rerank_error = None
    except Exception as e:  # don't let a reranker problem take down the embedding service
        rerank_model = None
        rerank_error = repr(e)
        print(f"[embed-service] reranker NOT loaded: {rerank_error}")

app = FastAPI(title="embed-service")


class EmbedRequest(BaseModel):
    texts: list[str]
    kind: Literal["query", "passage"] = "passage"


class EmbedResponse(BaseModel):
    vectors: list[list[float]]
    dim: int


class RerankRequest(BaseModel):
    query: str
    passages: list[str]


class RerankResponse(BaseModel):
    scores: list[float]  # one score per passage, same order as the request; higher = more relevant


@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE, "model": MODEL_ID,
            "reranker": RERANK_MODEL_ID if rerank_model is not None else None,
            "reranker_error": rerank_error}


@app.post("/rerank", response_model=RerankResponse)
def rerank(req: RerankRequest):
    if rerank_model is None:
        # 503 = "service unavailable"; search.py treats this as "skip reranking".
        raise HTTPException(status_code=503, detail=f"reranker not loaded: {rerank_error}")
    scores = []
    for i in range(0, len(req.passages), 10):  # batches of 10 pairs keep memory use low
        # Prompt format required by this model (from its model card).
        texts = [f"question:{req.query} \n \n passage:{p}" for p in req.passages[i:i + 10]]
        batch = rerank_tokenizer(texts, padding=True, truncation=True,
                                 max_length=RERANK_MAX_LEN, return_tensors="pt")
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        with torch.inference_mode():  # no gradient bookkeeping: faster, less memory
            logits = rerank_model(**batch).logits
        scores += logits.view(-1).float().cpu().tolist()
    return RerankResponse(scores=scores)


# Plain `def` (not `async def`): FastAPI runs it in a worker thread, so the slow
# model call doesn't freeze the server's event loop.
@app.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest):
    # encode_query / encode_document add the model's prefixes for us
    # ("query: " / "passage: ", read from the model's config). Don't add them by hand too.
    encode = model.encode_query if req.kind == "query" else model.encode_document
    vectors = encode(
        req.texts,
        batch_size=8,
        normalize_embeddings=True,  # unit-length vectors -> cosine similarity == dot product
        convert_to_numpy=True,
    )
    # .tolist() turns the numpy array into plain Python lists so it can be sent as JSON
    return EmbedResponse(vectors=vectors.tolist(), dim=int(vectors.shape[1]))
