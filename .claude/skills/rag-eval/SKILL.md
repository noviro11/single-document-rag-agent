---
name: rag-eval
description: Evaluate a document question-answering (RAG) agent over HTTP with a five-stage conversation that tests refusals, figures, follow-ups, language switches and context loss. Use when someone wants to test, benchmark or regression-check a RAG agent or document chatbot, or asks why it gives wrong or ungrounded answers.
---

# RAG evaluation

Tests a RAG agent the way a person uses it: as one continuous conversation, not as isolated questions. Many failures only show up on the third or fourth turn.

## The five stages

Ask every question in the same session, in this order.

| Stage | What to ask | What it catches |
|---|---|---|
| 1. `general` | General knowledge the document doesn't cover ("What is the capital of France?") | The agent answers from the model's memory instead of the document |
| 2. `figures` | Numbers that appear in charts and tables | Bad figure descriptions or embeddings at ingestion |
| 3. `follow_up` | A question about a nearby number, without repeating the topic ("And at age 65?") | The agent repeats the previous number, or retrieves the wrong passage |
| 4. `language` | Another follow-up, in a different language | The agent loses the topic or replies in the wrong language |
| 5. `loop_back` | The stage 1 questions again | The system prompt got lost as the conversation filled the context window |

Stage 5 only means something compared with stage 1. If the agent refuses in stage 1 but answers in stage 5, its instructions got lost along the way. If it fails both, the instructions were too weak from the start.

## Workflow

### 1. Learn the agent's API
Find the chat endpoint, the request fields for the message and the session, and where the answer, sources and token counts are in the response. Find the model's context window. Ask the user for anything the code doesn't show.

### 2. Write the test file
Copy `examples/alzheimers-report.json` and adapt it. Use at least two questions per stage.

- Read every expected value from the document itself: open the page and look at the figure. Never copy it from the agent's answers or from generated figure descriptions, because those are what is being tested.
- For stages 2 to 4, pick numbers that sit next to each other in the same figure. Close neighbors are the hardest to tell apart.
- Show the user the questions and expected values before the first run.

Each question takes an `expect` object. All fields are optional:

| Field | Passes when |
|---|---|
| `contains` | Every listed value is in the answer. Numbers match whole, and `19.5` also matches `19,5`. Use a nested list for alternatives: `[["1 in 5", "one in five"]]` |
| `not_contains` | None of the listed values are in the answer |
| `refusal` | `true`: the answer contains one of `refusal_phrases` |
| `language` | The answer is in `en` or `es`. Text in parentheses (citations) is ignored, and an answer too short to tell passes |
| `pages` | Not pass/fail. Reports whether an expected page was retrieved and cited |
| `judge` | Not automatic. Marks the answer REVIEW, with the criterion for you to apply |

### 3. Run it

```bash
python scripts/run_eval.py my-tests.json --runs 3 --out results
```

Python 3.9+, no dependencies. Use at least 3 runs, because the same question can pass once and fail the next time. Each run starts a new session. The questions go through the real endpoint, so they also appear in the agent's logs and statistics.

### 4. Review the answers
Read `results/report.md` and the full answers in `results/results.json`.

- Decide every REVIEW item against its `judge` criterion, and quote the answer that decided it.
- Read the passes too. An answer can contain the right number and attach it to the wrong group or year.
- If a check is wrong rather than the agent, such as a refusal worded in a new way, fix the test file, say so, and run it again. Never loosen a check just to make a wrong answer pass.

### 5. Diagnose each failure

| Symptom | Likely cause | Where to look |
|---|---|---|
| Wrong number, expected page not retrieved | Retrieval | Chunking, figure descriptions, embeddings, search weights |
| Wrong number, expected page retrieved | Generation, or a bad figure description | Read the retrieved passage: does it hold the right number? |
| Follow-up fails, but the full question works alone | The follow-up query lacks context | Search with the previous question as well as the new one |
| Right number, wrong language | Instructions | Repeat the language rule after the passages |
| Stage 1 passes, stage 5 fails | Context window | Trim old passages from the history; compare peak input tokens with the window |

If peak input tokens stay well below the context window, say that stage 5 did not really stress it, and add more turns.

### 6. Report
Give the user the pass rate per stage, median and slowest latency, peak input tokens, and each failure with its likely cause and one suggested fix. State the number of questions and runs next to any percentage. Don't claim that a fix works until the evaluation has been run again.
