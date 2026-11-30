"""Per-session chat history in Redis.

Key  chat:{session_id}  ->  the full Pydantic AI message list as JSON bytes, expires after 24 h.

    history = await load_history(session_id)       # -> list[ModelMessage] to pass to agent.run
    await save_history(session_id, reply.all_messages_json)

Why `compact()`: each turn's tool results (5 chunks, ~2.5K tokens) stay in the message list.
Our context is 8K tokens, so after ~2 turns old passages would push out the current ones.
So when loading, we only give the model the earlier questions and answers (last 5 pairs),
which is all it needs to understand follow-ups like "and what about women?". Fresh
passages are retrieved again each turn anyway. (What gets saved back is that compacted
history + the newest full turn, so Redis never grows much either. The complete record of
every exchange lives in Postgres.)
"""

import os
from dataclasses import replace  # replace(obj, field=new) = copy of a dataclass with one field changed

import redis.asyncio as redis  # async version of the Redis client: calls are `await`-ed
from dotenv import load_dotenv
from pydantic_ai.messages import (
    ModelMessage, ModelMessagesTypeAdapter, ModelRequest, ModelResponse, TextPart, UserPromptPart,
)

load_dotenv()

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
TTL_SECONDS = 24 * 3600
MAX_MESSAGES = 10  # = last 5 question/answer pairs sent to the model

_redis = redis.from_url(REDIS_URL)  # connection pool, created once


def _key(session_id: str) -> str:
    return f"chat:{session_id}"


def compact(messages: list[ModelMessage]) -> list[ModelMessage]:
    """Keep only user questions and the model's text answers; drop tool calls/results,
    thinking, and system parts. Then keep only the last MAX_MESSAGES."""
    out = []
    for m in messages:
        if isinstance(m, ModelRequest):
            parts = [p for p in m.parts if isinstance(p, UserPromptPart)]
        elif isinstance(m, ModelResponse):
            parts = [p for p in m.parts if isinstance(p, TextPart)]
        else:
            parts = []
        if parts:  # a response that only called a tool has no text -> drop the whole message
            out.append(replace(m, parts=parts))
    return out[-MAX_MESSAGES:]


async def load_history(session_id: str) -> list[ModelMessage]:
    raw = await _redis.get(_key(session_id))  # None if the session is new or expired
    if raw is None:
        return []
    # validate_json turns the stored JSON back into Pydantic AI message objects.
    return compact(ModelMessagesTypeAdapter.validate_json(raw))


async def save_history(session_id: str, all_messages_json: bytes) -> None:
    # ex= sets the expiry; every new turn resets the 24 h countdown.
    await _redis.set(_key(session_id), all_messages_json, ex=TTL_SECONDS)


async def ping() -> bool:
    return await _redis.ping()
