"""Grade answers from an answer run with a local LLM judge (qwen3:8b).

Usage:
    python src/judge.py full_v1        # results/full_v1.jsonl -> results/full_v1_judged.jsonl

For each answer row, the judge sees ONLY the question, the reference answer and
the candidate answer: not the strategy, the model or the docs. It returns
    {"label": "correct" | "partial" | "incorrect" | "abstained", "reason": "..."}
using the rubric locked in docs/protocol.md ("abstained" is the protocol's "idk").
Score: correct 1, partial 0.5, otherwise 0.

The output is constrained to that JSON with Ollama structured outputs. The
"reason" field is generated first, so the label follows the reasoning.
Resumable: rows already judged without an error are skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone

import ollama

from config import ROOT
from run_experiment import load_run_config, load_questions, unload

JUDGE_MODEL = "qwen3:8b"
OPTIONS = {"num_ctx": 32768, "temperature": 0, "seed": 42, "num_predict": 512}
LABELS = ("correct", "partial", "incorrect", "abstained")
SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0, "abstained": 0.0}
SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "label": {"type": "string", "enum": list(LABELS)}},
    "required": ["reason", "label"],
}
JUDGE_PROMPT = """You are grading an answer to a question about the HTTPX Python library's documentation.
Compare the CANDIDATE answer with the REFERENCE answer. Treat the reference as the truth. Judge content, not style or length; extra correct detail is fine.

Labels:
- correct: every key point of the reference is present, and nothing contradicts it.
- partial: some key points are present, others are missing, and nothing wrong is stated as fact. Missing points the candidate openly says it cannot answer still count as partial.
- incorrect: the candidate states something that contradicts the reference, or leaves out key points without saying so.
- abstained: the candidate says it doesn't know or the information isn't available, and gives no substantive answer.

QUESTION:
{question}

REFERENCE:
{reference}

CANDIDATE:
{answer}

Respond with JSON: {{"reason": "<one or two sentences>", "label": "correct" | "partial" | "incorrect" | "abstained"}}"""


def latest_rows(path) -> dict[tuple, dict]:
    rows = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rows[(r["question_id"], r["strategy"], r["model"])] = r
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_name")
    args = ap.parse_args()

    cfg = load_run_config(args.run_name)
    questions = {q["id"]: q for q in load_questions(cfg)}
    answers = latest_rows(ROOT / "results" / f"{args.run_name}.jsonl")
    out = ROOT / "results" / f"{args.run_name}_judged.jsonl"
    judged = {k for k, r in latest_rows(out).items() if not r.get("error")}

    todo = [r for k, r in answers.items() if k not in judged and not r.get("error")]
    skipped_errors = sum(1 for r in answers.values() if r.get("error"))
    print(f"Judge {JUDGE_MODEL} on {args.run_name}: {len(answers)} answers, {len(todo)} to judge, "
          f"{len(judged)} already judged, {skipped_errors} answer rows with errors skipped", flush=True)
    if not todo:
        return

    client = ollama.Client()
    unload(client, cfg["model"])  # don't share 16 GB RAM with the answer model
    for n, r in enumerate(todo, 1):
        q = questions[r["question_id"]]
        row = {
            "run": args.run_name,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "question_id": r["question_id"],
            "strategy": r["strategy"],
            "model": r["model"],
            "type": r["type"],
            "judge_model": JUDGE_MODEL,
            "label": None,
            "score": None,
            "reason": None,
            "raw": None,
            "judge_latency_s": None,
            "error": None,
        }
        prompt = JUDGE_PROMPT.format(question=q["question"], reference=q["reference_answer"],
                                     answer=(r["answer"] or "").strip())
        t0 = time.perf_counter()
        try:
            resp = client.chat(model=JUDGE_MODEL, messages=[{"role": "user", "content": prompt}], think=False,
                               format=SCHEMA, options=OPTIONS, keep_alive="10m")
            row["raw"] = resp.message.content
            if "</think>" in (resp.message.content or "") or resp.message.thinking:
                raise ValueError("judge thinking leaked")
            if resp.done_reason == "length":
                raise ValueError("judge output cut off")
            parsed = json.loads(resp.message.content)
            if parsed.get("label") not in LABELS:
                raise ValueError(f"bad label {parsed.get('label')!r}")
            row["label"], row["reason"] = parsed["label"], parsed.get("reason", "")
            row["score"] = SCORE[row["label"]]
        except Exception as e:  # recorded and retried on the next run
            row["error"] = f"{type(e).__name__}: {e}"
        row["judge_latency_s"] = round(time.perf_counter() - t0, 2)
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[{n}/{len(todo)}] {r['strategy']:<13} {r['question_id']} {row['label'] or row['error']} "
              f"({row['judge_latency_s']}s)", flush=True)
    print(f"Results -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
