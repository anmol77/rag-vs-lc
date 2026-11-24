"""Long-context feasibility test: full corpus + one question -> local Qwen3 models.

Usage:
    python src/lc_feasibility.py [--question-id q01] [--models MODEL ...]

For each model, sends the whole cleaned HTTPX docs corpus plus one question
from the question set to Ollama, with num_ctx=32768, temperature=0 and
Qwen3 thinking disabled. Appends one JSON record per model to
results/feasibility.jsonl.

Ollama silently truncates prompts longer than num_ctx, so every record has
`truncation_risk`, set when prompt_eval_count + num_predict exceeds num_ctx.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import ollama

from corpus import build_context, load_corpus

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "data" / "questions" / "pilot_v1.jsonl"
RESULTS = ROOT / "results" / "feasibility.jsonl"

NUM_CTX = 32768
NUM_PREDICT = 1024  # cap on answer length; also reserves room in the context window
OPTIONS = {"num_ctx": NUM_CTX, "temperature": 0, "seed": 0, "num_predict": NUM_PREDICT}

SYSTEM_PROMPT = (
    "You are answering questions about the HTTPX Python library. "
    "Use only the documentation provided by the user. "
    "If the documentation does not contain the answer, say so. "
    "Answer concisely."
)


def load_question(qid: str) -> dict:
    for line in QUESTIONS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            q = json.loads(line)
            if q["id"] == qid:
                return q
    sys.exit(f"Question id {qid!r} not found in {QUESTIONS}")


def build_user_message(context: str, question: str) -> str:
    # Question goes after the documents: long-context models tend to do better
    # when the query comes at the end.
    return f"<documentation>\n{context}\n</documentation>\n\nQuestion: {question}"


def ns_to_s(ns: int | None) -> float | None:
    return round(ns / 1e9, 3) if ns is not None else None


def run(client: ollama.Client, model: str, user_message: str) -> dict:
    t0 = time.perf_counter()
    resp = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        think=False,
        options=OPTIONS,
        keep_alive=0,  # unload afterwards so the two models never share RAM
    )
    wall = time.perf_counter() - t0
    prompt_tokens = resp.prompt_eval_count or 0
    return {
        "prompt_eval_count": resp.prompt_eval_count,
        "eval_count": resp.eval_count,
        "latency_s": round(wall, 3),
        "load_s": ns_to_s(resp.load_duration),
        "prompt_eval_s": ns_to_s(resp.prompt_eval_duration),
        "eval_s": ns_to_s(resp.eval_duration),
        "ollama_total_s": ns_to_s(resp.total_duration),
        "done_reason": resp.done_reason,
        "truncation_risk": prompt_tokens + NUM_PREDICT > NUM_CTX,
        "thinking_present": bool(resp.message.thinking),
        # Thinking-only models (e.g. Qwen3-*-Thinking-2507) ignore think=False and
        # put their reasoning in the answer, ending with a bare </think> tag.
        "thinking_leaked": "</think>" in (resp.message.content or ""),
        "answer": resp.message.content,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--question-id", default="q01")
    # 4B: the Instruct-2507 build. The plain `qwen3:4b` tag is Thinking-2507,
    # which ignores think=False.
    ap.add_argument("--models", nargs="+", default=["qwen3:4b-instruct-2507-q4_K_M", "qwen3:8b"])
    ap.add_argument("--host", default=None, help="Ollama host (default: OLLAMA_HOST or localhost:11434)")
    args = ap.parse_args()

    q = load_question(args.question_id)
    docs = load_corpus()
    user_message = build_user_message(build_context(docs), q["question"])
    client = ollama.Client(host=args.host)

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    print(f"Question {q['id']} ({q['type']}): {q['question']}")
    print(f"Corpus: {len(docs)} files, {len(user_message):,} chars in user message\n")

    for model in args.models:
        print(f"Running {model} ...", flush=True)
        try:
            result = run(client, model, user_message)
        except (ollama.ResponseError, ConnectionError) as e:
            print(f"  ERROR: {e}\n")
            result = {"error": str(e)}

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": model,
            "question_id": q["id"],
            "question_type": q["type"],
            "question": q["question"],
            "reference_answer": q["reference_answer"],
            "num_ctx": NUM_CTX,
            "options": OPTIONS,
            "think": False,
            "corpus_files": len(docs),
            **result,
        }
        with RESULTS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        if "error" not in result:
            print(f"  prompt_eval_count={result['prompt_eval_count']}  eval_count={result['eval_count']}  "
                  f"latency={result['latency_s']}s (load {result['load_s']}s, prompt {result['prompt_eval_s']}s, "
                  f"gen {result['eval_s']}s)  done_reason={result['done_reason']}")
            if result["truncation_risk"]:
                print(f"  WARNING: prompt + num_predict exceeds num_ctx={NUM_CTX}; the prompt may have been truncated")
            if result["thinking_present"] or result["thinking_leaked"]:
                print("  WARNING: model produced thinking output despite think=False")
            print(f"  answer: {result['answer']}\n")

    print(f"Results appended to {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
