"""Run the 25-question evaluation set against the local RAG API.

Reads questions.json, sends each question to POST /chat as a NEW conversation,
saves every raw response to results.json, and prints a first automatic score.
The automatic score is only a first pass: every row is checked by hand afterwards.

Uses only the Python standard library. Usage:

    export RAG_TOKEN="<access_token from /auth/register>"
    python3 run_eval.py

Optional: RAG_URL (default http://127.0.0.1:8001), RAG_DELAY seconds between
questions (default 6, to stay inside free-tier LLM rate limits).
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE_URL = os.environ.get("RAG_URL", "http://127.0.0.1:8001").rstrip("/")
TOKEN = os.environ.get("RAG_TOKEN", "").strip()
DELAY = float(os.environ.get("RAG_DELAY", "6"))
TIMEOUT = 90

# Document titles exactly as entered when uploading through POST /documents.
SOURCE_TITLES = {
    "handbook": "Employee Handbook",
    "security": "IT Security Policy",
}
REFUSAL_MARKERS = ("couldn't find", "could not find", "couldn’t find")


def ask(question: str) -> dict:
    body = json.dumps({"message": question}).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/chat",
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {TOKEN}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            return {"status": resp.status, "body": json.loads(resp.read().decode("utf-8"))}
    except urllib.error.HTTPError as err:
        return {"status": err.code, "error": err.read().decode("utf-8", "replace")}
    except Exception as err:  # timeout, connection refused, bad JSON
        return {"status": None, "error": repr(err)}


def auto_score(q: dict, body: dict) -> tuple[str, str]:
    answer = (body.get("answer") or "").strip()
    sources = body.get("sources") or []
    titles = [s.get("document_title") for s in sources]
    lower = answer.lower()
    refused = any(m in lower for m in REFUSAL_MARKERS)

    if body.get("is_degraded"):
        return "CHECK", "degraded response"

    if q["expected_behaviour"] == "refuse":
        if refused and not sources:
            return "PASS", "refused, no sources"
        if refused:
            return "CHECK", "refused but returned sources"
        return "FAIL", "answered instead of refusing"

    missing = [m for m in q["must_contain"] if m.lower() not in lower]
    want_title = SOURCE_TITLES[q["expected_source"]]
    if refused:
        return "FAIL", "refused an answerable question"
    if want_title not in titles:
        return "FAIL", f"expected source '{want_title}' not cited"
    if missing:
        return "CHECK", f"key facts not found verbatim: {missing}"
    return "PASS", "facts and source match"


def main() -> int:
    if not TOKEN:
        print("Set RAG_TOKEN first (the access_token from /auth/register).")
        return 1

    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))["questions"]
    results = []
    for i, q in enumerate(questions, 1):
        reply = ask(q["question"])
        if reply.get("status") == 200:
            verdict, reason = auto_score(q, reply["body"])
        else:
            verdict, reason = "ERROR", f"HTTP {reply.get('status')}: {reply.get('error', '')[:120]}"
        results.append({**q, "verdict": verdict, "reason": reason, "response": reply})
        print(f"[{i:2}/{len(questions)}] {verdict:5}  {q['question']}  ({reason})")
        if i < len(questions):
            time.sleep(DELAY)

    (HERE / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    counts = {}
    for r in results:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    print("\nAutomatic first pass:", ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    print("Saved every raw response to results.json. Check each CHECK, FAIL and ERROR row by hand.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
