#!/usr/bin/env python3
"""Run a staged conversation against a RAG agent and check every answer.

    python run_eval.py tests.json --runs 3 --out results

Writes results/results.json (every answer) and results/report.md (summary).
Exit code: 0 = no failures, 1 = at least one failure, 2 = bad test file.
"""

import argparse
import json
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

STAGES = ["general", "figures", "follow_up", "language", "loop_back"]
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
# Common words that exist in one language and not the other.
WORDS = {
    "en": {"the", "of", "and", "is", "are", "have", "with", "people", "that", "at", "for", "report", "doesn't"},
    "es": {"el", "los", "las", "de", "del", "que", "es", "son", "tienen", "con", "personas", "para", "por", "una", "años", "informe"},
}


def dig(data, path):
    """Read a dotted path such as 'result.answer'. Returns None if any part is missing."""
    for part in path.split(".") if path else []:
        if isinstance(data, list) and part.isdigit() and int(part) < len(data):
            data = data[int(part)]
        elif isinstance(data, dict):
            data = data.get(part)
        else:
            return None
    return data if path else None


def normalize(text):
    return text.casefold().replace("’", "'")


def has(value, answer):
    """Is value in the answer? Numbers must match whole, so 5.1 is not found in 15.1."""
    value, answer = normalize(str(value)), normalize(answer)
    if NUMBER.fullmatch(value):
        pattern = r"[.,]".join(re.escape(p) for p in re.split(r"[.,]", value))
        return re.search(rf"(?<!\d)(?<!\d[.,]){pattern}(?!\d|[.,]\d)", answer) is not None
    return re.search(rf"(?<!\w){re.escape(value)}(?!\w)", answer) is not None


def detect_language(answer):
    """Return 'en', 'es', or None if there is too little text to tell."""
    # Citations are in parentheses and quote section names in the document's language, not the answer's.
    answer = re.sub(r"\([^()]*\)", " ", answer)
    words = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", normalize(answer))
    scores = {lang: sum(w in vocab for w in words) for lang, vocab in WORDS.items()}
    if scores["en"] == scores["es"]:
        return None
    return max(scores, key=scores.get)


def check(answer, expect, refusal_phrases):
    """Return the list of reasons this answer fails (empty = it passes)."""
    problems = []
    for value in expect.get("contains", []):
        options = value if isinstance(value, list) else [value]
        if not any(has(o, answer) for o in options):
            problems.append("missing " + " or ".join(map(str, options)))
    for value in expect.get("not_contains", []):
        if has(value, answer):
            problems.append(f"contains {value}")
    if expect.get("refusal") and not any(normalize(p) in normalize(answer) for p in refusal_phrases):
        problems.append("did not refuse")
    if expect.get("language"):
        found = detect_language(answer)
        if found and found != expect["language"]:  # None = undetermined (e.g. just "13.2%"): not a failure
            problems.append(f"language is {found}, expected {expect['language']}")
    return problems


def ask(target, session, message):
    body = {**target.get("extra_body", {}), target["message_field"]: message, target["session_field"]: session}
    request = urllib.request.Request(
        target["url"], data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=target.get("timeout_s", 120)) as response:
        return json.loads(response.read())


def run_question(target, session, q, refusal_phrases):
    expect = q.get("expect", {})
    row = {"id": q["id"], "stage": q["stage"], "message": q["message"], "answer": None, "problems": []}
    start = time.perf_counter()
    try:
        data = ask(target, session, q["message"])
    except urllib.error.HTTPError as e:
        row["problems"] = [f"HTTP {e.code}: {e.read().decode(errors='replace')[:200]}"]
    except (OSError, ValueError) as e:  # refused, timed out, or not JSON
        row["problems"] = [f"request failed: {e}"]
    row["latency_s"] = round(time.perf_counter() - start, 2)
    if row["problems"]:
        return {**row, "status": "ERROR"}

    answer = dig(data, target["answer_path"])
    if not isinstance(answer, str) or not answer.strip():
        return {**row, "status": "ERROR", "problems": [f"no answer at '{target['answer_path']}'"]}
    row["answer"] = answer
    row["input_tokens"] = dig(data, target.get("input_tokens_path"))
    row["sources"] = dig(data, target.get("sources_path"))

    if expect.get("pages"):
        page_field = target.get("source_page_field", "page")
        retrieved = {s.get(page_field) for s in row["sources"] or [] if isinstance(s, dict)}
        cited = {int(n) for n in re.findall(r"\bp(?:age|ág|ágina)?s?\.?\s*(\d+)", normalize(answer))}
        row["page_retrieved"] = bool(retrieved & set(expect["pages"])) if row["sources"] is not None else None
        row["page_cited"] = bool(cited & set(expect["pages"]))

    row["problems"] = check(answer, expect, refusal_phrases)
    row["judge"] = expect.get("judge")
    row["status"] = "FAIL" if row["problems"] else "REVIEW" if row["judge"] else "PASS"
    return row


def report(tests, rows, runs):
    window = tests["target"].get("context_window")
    count = lambda subset, status: sum(r["status"] == status for r in subset)
    yes = lambda value: {True: "yes", False: "no", None: "n/a"}[value]
    cell = lambda text: " ".join(str(text).split()).replace("|", "\\|")
    lines = [f"# RAG evaluation: {tests.get('name', 'untitled')}", "",
             f"{len(tests['questions'])} questions x {runs} run(s). REVIEW answers still need a decision.", "",
             "| Stage | Pass | Fail | Error | Review |", "|---|---|---|---|---|"]
    for stage in STAGES:
        subset = [r for r in rows if r["stage"] == stage]
        if subset:
            lines.append(f"| {stage} | " + " | ".join(
                str(count(subset, s)) for s in ("PASS", "FAIL", "ERROR", "REVIEW")) + " |")
    lines.append("| **total** | " + " | ".join(
        str(count(rows, s)) for s in ("PASS", "FAIL", "ERROR", "REVIEW")) + " |")

    times = [r["latency_s"] for r in rows if r["status"] != "ERROR"]
    if times:
        lines += ["", f"Latency: median {statistics.median(times):.1f} s, slowest {max(times):.1f} s."]
    tokens = [r["input_tokens"] for r in rows if isinstance(r.get("input_tokens"), (int, float))]
    if tokens:
        share = f" ({max(tokens) / window:.0%} of the {window}-token context window)" if window else ""
        lines += ["", f"Peak input tokens in one turn: {max(tokens)}{share}."]

    paged = [r for r in rows if "page_cited" in r]
    if paged:
        lines += ["", "## Expected pages", "", "| Run | Question | Status | Retrieved | Cited |", "|---|---|---|---|---|"]
        lines += [f"| {r['run']} | {r['id']} | {r['status']} | {yes(r['page_retrieved'])} | {yes(r['page_cited'])} |"
                  for r in paged]

    attention = [r for r in rows if r["status"] != "PASS"]
    if attention:
        lines += ["", "## Failures and reviews", "", "| Run | Question | Status | Why | Answer |", "|---|---|---|---|---|"]
        lines += [f"| {r['run']} | {r['id']} | {r['status']} | {cell('; '.join(r['problems']) or r['judge'])} "
                  f"| {cell(r['answer'] or '')[:300]} |" for r in attention]
    return "\n".join(lines) + "\n"


def validate(tests):
    target = tests.get("target", {})
    for key in ("url", "message_field", "session_field", "answer_path"):
        if not target.get(key):
            raise ValueError(f"target.{key} is missing")
    if not str(target["url"]).startswith(("http://", "https://")):
        raise ValueError("target.url must start with http:// or https://")
    if not tests.get("questions"):
        raise ValueError("there are no questions")
    seen = set()
    for q in tests["questions"]:
        for key in ("id", "stage", "message"):
            if not q.get(key):
                raise ValueError(f"a question is missing '{key}': {q}")
        if q["stage"] not in STAGES:
            raise ValueError(f"{q['id']}: unknown stage '{q['stage']}', use one of {', '.join(STAGES)}")
        if q["id"] in seen:
            raise ValueError(f"the id '{q['id']}' is used twice")
        seen.add(q["id"])
        if not set(q.get("expect", {})) & {"contains", "not_contains", "refusal", "language", "judge"}:
            raise ValueError(f"{q['id']}: nothing to check, so it would always pass")
        if q["expect"].get("refusal") and not tests.get("refusal_phrases"):
            raise ValueError(f"{q['id']}: expects a refusal, but refusal_phrases is empty")
        if q["expect"].get("language") not in (None, *WORDS):
            raise ValueError(f"{q['id']}: language must be one of {', '.join(WORDS)}")


def main():
    parser = argparse.ArgumentParser(description="Run a staged conversation against a RAG agent.")
    parser.add_argument("tests", type=Path, help="JSON test file")
    parser.add_argument("--runs", type=int, default=3, help="how many times to repeat the conversation (default 3)")
    parser.add_argument("--out", type=Path, default=Path("results"), help="output folder (default results)")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    try:
        tests = json.loads(args.tests.read_text(encoding="utf-8"))
        validate(tests)
    except (OSError, ValueError) as e:
        print(f"Problem with the test file: {e}", file=sys.stderr)
        return 2

    rows = []
    for run in range(1, args.runs + 1):
        session = f"rag-eval-{uuid.uuid4()}"  # a new conversation for every run
        for q in tests["questions"]:
            row = {"run": run, **run_question(tests["target"], session, q, tests.get("refusal_phrases", []))}
            rows.append(row)
            print(f"[run {run}] {row['status']:6} {row['latency_s']:6.1f}s  {row['id']}  {'; '.join(row['problems'])}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    text = report(tests, rows, args.runs)
    (args.out / "report.md").write_text(text, encoding="utf-8")
    print("\n" + text)
    return 1 if any(r["status"] in ("FAIL", "ERROR") for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
