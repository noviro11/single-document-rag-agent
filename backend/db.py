"""PostgreSQL: one row per chat exchange; source of the /admin statistics.

    init_db()                         # on startup: create the table if missing
    log_exchange(session_id=..., question=..., ...)
    get_stats() / get_conversations(limit)

Uses psycopg 3 (the current PostgreSQL driver). A ConnectionPool keeps a few connections
open so each request doesn't pay the cost of connecting.
These functions are synchronous; FastAPI runs the plain-`def` admin endpoints in a thread,
and the single INSERT per /chat is a few milliseconds, so that's fine for this project.
"""

import os

from dotenv import load_dotenv
from psycopg.rows import dict_row        # makes fetch*() return dicts instead of tuples
from psycopg.types.json import Jsonb     # wraps a Python list/dict so it's stored as JSONB
from psycopg_pool import ConnectionPool

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://rag:rag@localhost:5432/rag")

# open=False: don't connect at import time; init_db() opens it when the app starts.
pool = ConnectionPool(DATABASE_URL, min_size=1, max_size=5, open=False,
                      kwargs={"row_factory": dict_row})

# Section 7 schema + the optional retrieval_ms column (time spent in search_paper).
SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
  id            SERIAL PRIMARY KEY,
  session_id    TEXT        NOT NULL,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
  question      TEXT        NOT NULL,
  answer        TEXT        NOT NULL,
  input_tokens  INT,
  output_tokens INT,
  latency_ms    INT,
  model         TEXT,
  sources       JSONB,
  retrieval_ms  INT
);
CREATE INDEX IF NOT EXISTS messages_created_at_idx ON messages (created_at DESC);
"""


def init_db() -> None:
    pool.open()
    # `with pool.connection()` borrows a connection and commits automatically at the end
    # of the block (or rolls back if an exception happens inside it).
    with pool.connection() as conn:
        conn.execute(SCHEMA)


def close_db() -> None:
    pool.close()


def log_exchange(*, session_id: str, question: str, answer: str, input_tokens: int,
                 output_tokens: int, latency_ms: int, model: str, sources: list[dict],
                 retrieval_ms: int) -> int:
    # The `*` in the signature forces keyword arguments: log_exchange(session_id=..., ...),
    # so the many int arguments can't be passed in the wrong order by accident.
    with pool.connection() as conn:
        row = conn.execute(
            """INSERT INTO messages (session_id, question, answer, input_tokens, output_tokens,
                                     latency_ms, model, sources, retrieval_ms)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
            # %s placeholders = psycopg fills them in safely (no SQL injection).
            (session_id, question, answer, input_tokens, output_tokens,
             latency_ms, model, Jsonb(sources), retrieval_ms),
        ).fetchone()
    return row["id"]


def get_stats() -> dict:
    with pool.connection() as conn:
        row = conn.execute("""
            SELECT COUNT(*)                                  AS total_queries,
                   COUNT(DISTINCT session_id)                AS total_sessions,
                   COALESCE(AVG(latency_ms), 0)::float       AS avg_latency_ms,
                   COALESCE(AVG(input_tokens), 0)::float     AS avg_input_tokens,
                   COALESCE(AVG(output_tokens), 0)::float    AS avg_output_tokens,
                   COALESCE(SUM(input_tokens), 0)::bigint    AS total_input_tokens,
                   COALESCE(SUM(output_tokens), 0)::bigint   AS total_output_tokens,
                   COALESCE(AVG(retrieval_ms), 0)::float     AS avg_retrieval_ms
            FROM messages
        """).fetchone()
    # COALESCE(x, 0): AVG/SUM return NULL on an empty table; this turns that into 0.
    return dict(row)


def get_conversations(limit: int = 50) -> list[dict]:
    with pool.connection() as conn:
        rows = conn.execute("""
            SELECT id, session_id, created_at, question, answer,
                   input_tokens, output_tokens, latency_ms, retrieval_ms, model
            FROM messages ORDER BY created_at DESC LIMIT %s
        """, (limit,)).fetchall()
    return rows
