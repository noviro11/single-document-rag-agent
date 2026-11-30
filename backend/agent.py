"""Pydantic AI agent: nemotron on Ollama + a `search_paper` tool over OpenSearch.

    from backend.agent import run_agent
    reply = await run_agent("How many people have Alzheimer's?", history=[])
    reply.answer, reply.sources, reply.input_tokens, reply.output_tokens, reply.all_messages_json

How a turn works:
  1. run_agent ALWAYS searches first (previous question + current message as the query)
     and puts the passages into the instructions for this turn.
  2. The LLM answers from them, or calls the `search_paper` tool if it needs more.
     Each tool call is one more request to Ollama; result.usage adds up all of them.
"""

import asyncio
import os
import time
from dataclasses import dataclass, field  # dataclass = class that auto-generates __init__ from its fields

from dotenv import load_dotenv
from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import ModelMessage, ModelRequest, UserPromptPart
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from backend.search import search, search_multi

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "nemotron-rag")
TOP_K = int(os.getenv("SEARCH_TOP_K", "5"))
# The model "thinks" before answering by default. Off = much faster + fewer output tokens.
LLM_THINKING = os.getenv("LLM_THINKING", "false").lower() == "true"

# Ollama speaks the OpenAI API, so we use Pydantic AI's OpenAI model pointed at Ollama.
# api_key is required by the client library but Ollama ignores it.
model = OpenAIChatModel(LLM_MODEL, provider=OpenAIProvider(base_url=OLLAMA_BASE_URL, api_key="ollama"))

INSTRUCTIONS = """\
You are an assistant that answers questions about ONE document: the Alzheimer's Association \
report "2025 Alzheimer's Disease Facts and Figures".

Rules:
- Passages retrieved for the current question are given below under "RETRIEVED PASSAGES". \
If they don't contain the answer, call the `search_paper` tool with a better query.
- Answer ONLY with information from the retrieved passages. Never use outside knowledge, \
and never reuse numbers from earlier answers unless the passages confirm them.
- If the passages don't contain the answer, say that the report doesn't cover it.
- EVERY answer must cite its source right after each fact, in the form (Section name, p. N), \
using the Section and Page shown in the passage the fact came from. \
Example: "An estimated 7.2 million Americans age 65+ have Alzheimer's dementia \
(3.2 Prevalence of Alzheimer's and other dementias in the United States, p. 21)."
- Be concise: a short paragraph or a few bullet points. Give exact numbers when the report has them.
- Answer in the same language the user wrote in (e.g. Spanish question -> Spanish answer).
"""


@dataclass
class ChatDeps:
    """Per-request state passed to tools ("dependencies"). A fresh one is made for every
    /chat call, so the tool can record what it retrieved for that request only."""
    sources: list[dict] = field(default_factory=list)  # default_factory: a NEW empty list per instance
    retrieval_ms: float = 0.0
    passages: str = ""  # pre-retrieved passages for this turn (see run_agent)


agent = Agent(
    model,
    deps_type=ChatDeps,
    instructions=INSTRUCTIONS,  # re-sent every turn (not stored in the history)
    model_settings={
        # extra_body = extra JSON fields added to the request; Ollama reads reasoning_effort.
        "extra_body": {"reasoning_effort": "medium" if LLM_THINKING else "none"},
        "temperature": 0.3,
    },
    retries=2,  # if the model sends malformed tool arguments, let it try again twice
)


# A function decorated with @agent.instructions is called on EVERY model request and its
# return value is appended to the instructions. Instructions are not stored in the message
# history, so these passages never pile up in Redis.
@agent.instructions
def retrieved_passages(ctx: RunContext[ChatDeps]) -> str:
    if not ctx.deps.passages:
        return ""
    # The reminder goes AFTER the passages: small models follow the most recent text best,
    # and the rules at the top get "forgotten" behind ~2.5K tokens of passages.
    return f"RETRIEVED PASSAGES:\n\n{ctx.deps.passages}\n\n{REMINDER}"


REMINDER = """\
REMEMBER (follow strictly):
1. Use ONLY the passages above. If the question is not about this report, or the passages \
don't answer it, reply only: "The report doesn't cover that." (in the user's language). \
Do not answer from general knowledge, even for easy questions.
2. After each fact, cite the Section and Page of the passage it came from, \
e.g. (4.3 Public health impact of deaths from Alzheimer's disease, p. 33).
3. Copy numbers and years exactly as written in the passages; don't attach a year or number \
to a different item than the passage does.
4. Reply in the language of the user's latest message: a question written in English gets an \
English answer; a question written in another language gets an answer in that language."""


def _retrieve(deps: ChatDeps, query: str, previous: str = "") -> str:
    """Run the search, record the chunks as sources, return them formatted for the LLM.
    `previous` = the user's previous question, for follow-ups (see search_multi)."""
    t = time.perf_counter()
    if previous:
        # Pool candidates from the bare message (finds a NEW topic) and previous+message
        # (resolves "and by 2060?"), then rerank against the bare message. Tested: this beat
        # searching with previous+message alone, which dragged in the old topic.
        hits = search_multi([query, f"{previous} {query}"], rerank_query=query, top_k=TOP_K)
    else:
        hits = search(query, top_k=TOP_K)
    deps.retrieval_ms += (time.perf_counter() - t) * 1000

    seen = {(s["page"], s["text"]) for s in deps.sources}
    for h in hits:
        if (h["page"], h["text"]) not in seen:  # avoid duplicates when we search twice
            deps.sources.append({"section": h["section"], "page": h["page"], "text": h["text"]})

    if not hits:
        return "No passages found."
    # What the LLM actually reads: numbered passages with their section and page.
    return "\n\n".join(
        f"[{i}] Section: {h['section']} | Page: {h['page']}\n{h['text']}"
        for i, h in enumerate(hits, start=1)
    )


# @agent.tool (not tool_plain) because we need `ctx` to save the retrieved chunks in ctx.deps.
# The docstring and type hints become the tool description the LLM sees.
# It's a plain `def`: Pydantic AI runs sync tools in a worker thread so they don't block.
@agent.tool
def search_paper(ctx: RunContext[ChatDeps], query: str) -> str:
    """Search the Alzheimer's report for MORE passages, when the retrieved ones aren't enough.

    Args:
        query: a short search query in English describing the information needed.
    """
    return _retrieve(ctx.deps, query)


def _last_user_question(history: list[ModelMessage]) -> str:
    """Text of the previous user message, used to make follow-up searches specific."""
    for m in reversed(history):  # walk backwards from the newest message
        if isinstance(m, ModelRequest):
            for p in m.parts:
                if isinstance(p, UserPromptPart) and isinstance(p.content, str):
                    return p.content
    return ""


@dataclass
class AgentReply:
    answer: str
    sources: list[dict]
    input_tokens: int
    output_tokens: int
    latency_ms: int
    retrieval_ms: int
    all_messages_json: bytes  # full conversation (history + this turn), to save in Redis


async def run_agent(message: str, history: list[ModelMessage]) -> AgentReply:
    deps = ChatDeps()
    t = time.perf_counter()
    # Always retrieve BEFORE the model runs (a 4B model often skips the tool on follow-ups and
    # answers from memory). For follow-ups, the previous question is also used (see _retrieve).
    # search is synchronous; asyncio.to_thread runs it in a thread so the server isn't blocked.
    deps.passages = await asyncio.to_thread(_retrieve, deps, message, _last_user_question(history))
    result = await agent.run(message, message_history=history, deps=deps)
    latency_ms = int((time.perf_counter() - t) * 1000)

    usage = result.usage  # a property in this version (not a method)
    return AgentReply(
        answer=result.output,
        sources=deps.sources,
        input_tokens=usage.input_tokens or 0,
        output_tokens=usage.output_tokens or 0,
        latency_ms=latency_ms,
        retrieval_ms=int(deps.retrieval_ms),
        all_messages_json=result.all_messages_json(),
    )
