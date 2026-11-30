"""Hybrid retrieval over the `paper_chunks` index: BM25 (keywords) + k-NN (meaning).

    from backend.search import search
    hits = search("How many Americans have Alzheimer's?", top_k=5)
    # -> [{"section", "page", "text", "chunk_type", "score"}, ...]

Quick manual test from the project root:
    uv run python -m backend.search "how much does dementia care cost"
(`-m backend.search` runs this file as a module, so `backend.` imports resolve.)

Main path: OpenSearch's `hybrid` query + the "hybrid-pipeline" search pipeline that
ingest.py created (it normalizes both score types to 0..1 and averages them 0.3/0.7).
Fallback: if that request fails, run BM25 and k-NN separately and merge with RRF in Python.
Then (RERANK=true): the top 20 are re-scored by the reranker and the best top_k are returned.
"""

import os
import sys

import httpx
from dotenv import load_dotenv
from opensearchpy import OpenSearch

load_dotenv()

OPENSEARCH_URL = os.getenv("OPENSEARCH_URL", "http://localhost:9200")
INDEX = os.getenv("OPENSEARCH_INDEX", "paper_chunks")
EMBED_URL = os.getenv("EMBED_URL", "http://localhost:8001")
SEARCH_PIPELINE = os.getenv("SEARCH_PIPELINE", "hybrid-pipeline")
# Rerank the top candidates with the cross-encoder in the embed service (POST /rerank).
RERANK = os.getenv("RERANK", "true").lower() == "true"

# Created once when the module is imported and reused (keeps HTTP connections open).
_client = OpenSearch(OPENSEARCH_URL)
_http = httpx.Client(timeout=60)

# Don't send the 2048 floats back with every hit — we only need the text + metadata.
_SOURCE = {"excludes": ["embedding"]}


def embed_query(text: str) -> list[float]:
    r = _http.post(f"{EMBED_URL}/embed", json={"texts": [text], "kind": "query"})
    r.raise_for_status()
    return r.json()["vectors"][0]


def _to_hit(h: dict, score: float) -> dict:
    s = h["_source"]
    return {"section": s.get("section", ""), "page": s.get("page", 0), "text": s["text"],
            "chunk_type": s.get("chunk_type", "text"), "score": round(float(score), 4)}


def _hybrid(query: str, vector: list[float], top_k: int, candidates: int) -> list[dict]:
    body = {
        "size": top_k,
        "_source": _SOURCE,
        "query": {
            "hybrid": {  # runs both sub-queries; the pipeline combines their scores
                "queries": [
                    {"match": {"text": query}},                                  # BM25
                    {"knn": {"embedding": {"vector": vector, "k": candidates}}},  # k-NN
                ]
            }
        },
    }
    res = _client.search(index=INDEX, body=body, params={"search_pipeline": SEARCH_PIPELINE})
    return [_to_hit(h, h["_score"]) for h in res["hits"]["hits"]]


def _rrf(query: str, vector: list[float], top_k: int, candidates: int, k: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion: score = sum over result lists of 1 / (k + rank).
    Uses only ranks, so the different score scales of BM25 and cosine don't matter."""
    bm25 = _client.search(index=INDEX, body={
        "size": candidates, "_source": _SOURCE, "query": {"match": {"text": query}}})
    knn = _client.search(index=INDEX, body={
        "size": candidates, "_source": _SOURCE,
        "query": {"knn": {"embedding": {"vector": vector, "k": candidates}}}})

    scores, docs = {}, {}
    for res in (bm25, knn):
        for rank, h in enumerate(res["hits"]["hits"], start=1):
            scores[h["_id"]] = scores.get(h["_id"], 0.0) + 1.0 / (k + rank)
            docs[h["_id"]] = h
    best = sorted(scores, key=scores.get, reverse=True)[:top_k]  # ids with the highest RRF score
    return [_to_hit(docs[i], scores[i]) for i in best]


def rerank(query: str, hits: list[dict], top_k: int) -> list[dict]:
    """Re-order hits with the cross-encoder reranker (embed service POST /rerank).
    If the reranker is off or fails, keep the hybrid order — retrieval never breaks."""
    try:
        r = _http.post(f"{EMBED_URL}/rerank",
                       json={"query": query, "passages": [h["text"] for h in hits]})
        r.raise_for_status()
    except Exception as e:
        print(f"[search] rerank skipped ({e!r})", file=sys.stderr)
        return hits[:top_k]
    for h, s in zip(hits, r.json()["scores"]):
        h["score"] = round(s, 4)  # replace the hybrid score with the reranker's score
    return sorted(hits, key=lambda h: h["score"], reverse=True)[:top_k]


def search_multi(queries: list[str], rerank_query: str, top_k: int = 5,
                 candidates: int = 20) -> list[dict]:
    """Pool hybrid results from several queries, then rerank the pool once.
    Used for follow-ups: [new message alone, previous question + new message]. The bare message
    finds the new topic if the user changed subject; the combined one resolves "and by 2060?"."""
    pool, seen = [], set()
    per_query = max(candidates // len(queries), top_k)  # split the candidate budget
    for q in queries:
        vector = embed_query(q)
        try:
            hits = _hybrid(q, vector, per_query, candidates)
        except Exception:
            hits = _rrf(q, vector, per_query, candidates)
        for h in hits:
            if h["text"] not in seen:  # same chunk found by both queries -> keep once
                seen.add(h["text"])
                pool.append(h)
    return rerank(rerank_query, pool, top_k) if RERANK else pool[:top_k]


def search(query: str, top_k: int = 5, candidates: int = 20) -> list[dict]:
    """Return the top_k most relevant chunks for `query`.
    With RERANK on: hybrid search fetches `candidates` chunks, the reranker keeps the best top_k."""
    vector = embed_query(query)  # embedded with the "query: " prefix by the embed service
    n = candidates if RERANK else top_k
    try:
        hits = _hybrid(query, vector, n, candidates)
    except Exception as e:  # e.g. pipeline missing -> still answer, just log why
        print(f"[search] hybrid query failed ({e!r}); using RRF fallback", file=sys.stderr)
        hits = _rrf(query, vector, n, candidates)
    return rerank(query, hits, top_k) if RERANK else hits


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "How many Americans are living with Alzheimer's dementia?"
    for i, hit in enumerate(search(q), start=1):
        print(f"\n#{i} score={hit['score']} page={hit['page']} [{hit['chunk_type']}] {hit['section']}")
        print("   " + hit["text"][:300].replace("\n", " "))
