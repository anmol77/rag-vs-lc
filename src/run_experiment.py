"""Answer questions with a local Ollama model under several context strategies.

Usage:
    python src/run_experiment.py <run_name>      # reads experiments/<run_name>.json
    python src/run_experiment.py smoke

For every question (in order) and every strategy in the run config, builds
a prompt, calls Ollama and appends one row to results/<run_name>.jsonl.

Strategies
  closed_book   no documents
  long_context  the whole cleaned corpus (corpus.load_corpus)
  rag_kN        the top-N chunks from retriever.retrieve, best first

Prompt (one template for every document-based strategy):
    <documentation>...</documentation>
    <doc_instruction>
    Question: ...
closed_book uses closed_book_instruction and no documentation block.

Resumable: a (question_id, strategy, model) that already has a row without an
error is skipped. Rows with an error are retried, and the new row is appended.
summarize.py uses the latest row per key.

Prompt caching: Ollama keeps the KV cache of earlier prompts and reuses any
shared prefix, while still reporting the full prompt_eval_count. Every
long_context prompt shares the ~28k-token corpus prefix, and rag_k5 shares
rag_k3's first chunks. Measured: a repeated 27.8k-token prompt "evaluated" in
0.09 s instead of 234 s. Interleaving strategies does NOT prevent this. With
`cold_start: true` (the default), the model is unloaded before every call so
no call reuses another's cache. Model load time is recorded separately
(load_s) and excluded from compute_latency_s.
`possible_cache_hit` flags any prompt evaluated faster than 1000 tok/s,
which is impossible cold on this machine.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import ollama

from config import ROOT
from corpus import build_context, load_corpus

_RAG = re.compile(r"^rag_k(\d+)$")
CACHE_HIT_TOK_PER_S = 1000  # cold prompt eval measured at 119-333 tok/s on this M3; warm reuse >= ~1800


def unload(client: ollama.Client, model: str) -> None:
    """Unload the model so the next call starts with an empty KV cache."""
    client.generate(model=model, prompt="", keep_alive=0)
    for _ in range(50):  # wait until Ollama reports it gone (usually immediate)
        if not any(m.model == model for m in client.ps().models):
            return
        time.sleep(0.1)


def ns_to_s(ns: int | None) -> float | None:
    return round(ns / 1e9, 3) if ns is not None else None


def load_run_config(run_name: str) -> dict:
    path = ROOT / "experiments" / f"{run_name}.json"
    if not path.is_file():
        sys.exit(f"Run config not found: {path}")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if cfg.get("name") != run_name:
        sys.exit(f"{path} has name={cfg.get('name')!r}; expected {run_name!r}")
    for s in cfg["strategies"]:
        if s not in ("closed_book", "long_context") and not _RAG.match(s):
            sys.exit(f"Unknown strategy {s!r}")
    return cfg


def load_questions(cfg: dict) -> list[dict]:
    qs = [json.loads(l) for l in (ROOT / cfg["questions"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = cfg.get("question_ids")
    if ids:
        by_id = {q["id"]: q for q in qs}
        missing = [i for i in ids if i not in by_id]
        if missing:
            sys.exit(f"question_ids not found: {missing}")
        qs = [by_id[i] for i in ids]
    return qs


def build_prompt(cfg: dict, question: str, documentation: str | None) -> str:
    p = cfg["prompt"]
    if documentation is None:
        return f"{p['closed_book_instruction']}\n\nQuestion: {question}"
    return f"<documentation>\n{documentation}\n</documentation>\n\n{p['doc_instruction']}\n\nQuestion: {question}"


def format_chunks(chunks: list[dict]) -> str:
    return "\n\n".join(
        f'<document path="{c["file"]}" section="{c["heading"]}">\n{c["text"]}\n</document>' for c in chunks
    )


def load_done(path: Path) -> set[tuple[str, str, str]]:
    done = set()
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # e.g. a half-written last line after a hard crash
            if not r.get("error"):
                done.add((r["question_id"], r["strategy"], r["model"]))
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_name")
    ap.add_argument("--host", default=None, help="Ollama host (default: OLLAMA_HOST or localhost:11434)")
    args = ap.parse_args()

    cfg = load_run_config(args.run_name)
    model, options = cfg["model"], cfg["options"]
    cold_start = cfg.get("cold_start", True)
    questions = load_questions(cfg)
    out = ROOT / "results" / f"{cfg['name']}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out)

    todo = [(q, s) for q in questions for s in cfg["strategies"] if (q["id"], s, model) not in done]
    print(f"Run {cfg['name']}: model={model}, {len(questions)} questions x {len(cfg['strategies'])} strategies; "
          f"{len(todo)} to do, {len(questions) * len(cfg['strategies']) - len(todo)} already done")
    if not todo:
        return

    full_corpus = build_context(load_corpus()) if any(s == "long_context" for _, s in todo) else None
    retriever = None
    if any(_RAG.match(s) for _, s in todo):
        from retriever import get_retriever
        retriever = get_retriever(str(ROOT / cfg["retrieval_config"]))
        retriever.retrieve("warm-up", 1)  # load the embedding model outside the timed calls

    client = ollama.Client(host=args.host)

    for n, (q, strategy) in enumerate(todo, 1):
        row = {
            "run": cfg["name"],
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "question_id": q["id"],
            "type": q["type"],
            "difficulty": q["difficulty"],
            "strategy": strategy,
            "model": model,
            "context": None,
            "chunk_ids": None,
            "retrieval_scores": None,
            "answer": None,
            "reference_answer": q["reference_answer"],
            "prompt_eval_count": None,
            "eval_count": None,
            "latency_s": None,
            "compute_latency_s": None,
            "retrieval_latency_s": 0.0,
            "llm_latency_s": None,
            "load_s": None,
            "prompt_eval_s": None,
            "eval_s": None,
            "cold_start": cold_start,
            "done_reason": None,
            "truncation_risk": None,
            "possible_cache_hit": None,
            "thinking_leaked": None,
            "error": None,
        }
        t_start = time.perf_counter()
        try:
            if strategy == "closed_book":
                row["context"] = "none"
                prompt = build_prompt(cfg, q["question"], None)
            elif strategy == "long_context":
                row["context"] = "full_corpus"
                prompt = build_prompt(cfg, q["question"], full_corpus)
            else:
                k = int(_RAG.match(strategy).group(1))
                t0 = time.perf_counter()
                hits = retriever.retrieve(q["question"], k)
                row["retrieval_latency_s"] = round(time.perf_counter() - t0, 4)
                row["context"] = "retrieved"
                row["chunk_ids"] = [cid for cid, _ in hits]
                row["retrieval_scores"] = [round(s, 4) for _, s in hits]
                prompt = build_prompt(cfg, q["question"], format_chunks([retriever.by_id[c] for c in row["chunk_ids"]]))

            if cold_start:
                unload(client, model)  # not timed: keeps cache reuse out of the measurement
            t0 = time.perf_counter()
            resp = client.chat(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                think=cfg["think"],
                options=options,
                keep_alive=cfg.get("keep_alive"),
            )
            row["llm_latency_s"] = round(time.perf_counter() - t0, 3)
            row["answer"] = resp.message.content
            row["prompt_eval_count"] = resp.prompt_eval_count
            row["eval_count"] = resp.eval_count
            row["done_reason"] = resp.done_reason
            row["load_s"] = ns_to_s(resp.load_duration)
            row["prompt_eval_s"] = ns_to_s(resp.prompt_eval_duration)
            row["eval_s"] = ns_to_s(resp.eval_duration)
            row["compute_latency_s"] = round(
                row["retrieval_latency_s"] + (row["prompt_eval_s"] or 0) + (row["eval_s"] or 0), 3)
            row["truncation_risk"] = (resp.prompt_eval_count or 0) + options["num_predict"] > options["num_ctx"]
            # prompt_eval_count includes cached tokens, so detect reuse by speed instead.
            pe_s = resp.prompt_eval_duration / 1e9 if resp.prompt_eval_duration else 0
            row["possible_cache_hit"] = bool(pe_s) and (resp.prompt_eval_count or 0) / pe_s > CACHE_HIT_TOK_PER_S
            row["thinking_leaked"] = bool(resp.message.thinking) or "</think>" in (resp.message.content or "")
        except Exception as e:  # keep going; the row records the failure and is retried on resume
            row["error"] = f"{type(e).__name__}: {e}"
        row["latency_s"] = round(time.perf_counter() - t_start, 3)

        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

        status = row["error"] or (
            f"in={row['prompt_eval_count']} out={row['eval_count']} {row['latency_s']}s "
            f"(compute {row['compute_latency_s']}s, load {row['load_s']}s)"
            + (" TRUNCATION RISK" if row["truncation_risk"] else "")
            + (" CACHE HIT?" if row["possible_cache_hit"] else "")
            + (" THINKING LEAKED" if row["thinking_leaked"] else "")
        )
        print(f"[{n}/{len(todo)}] {q['id']} {strategy:<13} {status}", flush=True)

    print(f"Results -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
