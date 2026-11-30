"""Answer questions with a local Ollama model under several context strategies.

Usage:
    python src/run_experiment.py <run_name>      # reads experiments/<run_name>.json
    python src/run_experiment.py full_v1

For every (strategy, question) in the run config, builds a prompt, calls
Ollama and appends one row to results/<run_name>.jsonl.

Strategies
  closed_book   no documents
  long_context  the whole cleaned corpus (corpus.load_corpus)
  rag_kN        the top-N chunks from the retriever, best first

Prompt (one template for every document-based strategy):
    <documentation>...</documentation>
    <doc_instruction>
    Question: ...
closed_book uses closed_book_instruction and no documentation block.

Loop order: config `loop_order` is "strategy" (all questions for one strategy,
then the next, in the config's strategy order) or "question". Default "question".

Phases
  1. Retrieval (if any rag_kN is pending): warm up the embedding model, then
     retrieve the top max(N) chunks once per question (timed), and unload the
     embedding model to free RAM for the LLM. rag_kN uses the first N of those
     chunks. The ranking is identical to retrieving N directly, since all
     chunks are scored either way.
  2. LLM warm-up: one untimed, unrecorded call so one-time startup costs
     (loading weights into the OS file cache, GPU init) don't land on the
     first measured call.
  3. Timed calls.

Token counts: prompt_eval_count comes from Ollama. prompt_tokens_counted is
an independent count of the same prompt, using the config's `tokenizer` (a
Hugging Face id) with the chat template applied. token_count_match records
whether the two agree; they matched exactly on all 20 smoke rows.

Prompt caching: Ollama reuses the KV cache of any shared prompt prefix while
still reporting the full prompt_eval_count. Measured: a repeated 27.8k-token
prompt "evaluated" in 0.09 s instead of 234 s. Strategy-grouped runs make
this worse, because consecutive long_context prompts share ~28k tokens. With
`cold_start: true` (the default), the model is unloaded before every call.
`cache_hit` is true when the prompt was evaluated faster than
CACHE_HIT_TOK_PER_S, which is impossible cold on this machine (cold runs
measured 35-333 tok/s, a warm repeat >= ~1800 tok/s).

Resumable: a (question_id, strategy, model) that already has a row without an
error is skipped. Rows with an error are retried, and the new row is
appended. summarize.py uses the latest row per key.
"""

from __future__ import annotations

import argparse
import gc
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
CACHE_HIT_TOK_PER_S = 1000
EMBED_WARMUP_QUERIES = [
    "How do I configure a timeout for requests?",
    "What is the difference between the sync and async clients, and when should I use each one?",
    "Which environment variables does the library read for proxy configuration?",
]
LLM_WARMUP_PROMPT = "Reply with the single word: ready."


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
    if cfg.get("loop_order", "question") not in ("question", "strategy"):
        sys.exit(f"loop_order must be 'question' or 'strategy', got {cfg['loop_order']!r}")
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


class PromptCounter:
    """Count prompt tokens the way the model sees them (chat template applied)."""

    def __init__(self, hf_id: str):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(hf_id)

    def __call__(self, prompt: str) -> int:
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
        return len(self.tok(text, add_special_tokens=False)["input_ids"])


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


def retrieval_phase(cfg: dict, todo: list[tuple[dict, str]]) -> tuple[dict, dict]:
    """Retrieve once per question (top max k), timed after warm-up; then free the embedder."""
    from retriever import get_retriever

    rag_todo = [(q, s) for q, s in todo if _RAG.match(s)]
    if not rag_todo:
        return {}, {}
    max_k = max(int(_RAG.match(s).group(1)) for _, s in rag_todo)
    retriever = get_retriever(str(ROOT / cfg["retrieval_config"]))
    for wq in EMBED_WARMUP_QUERIES:
        retriever.retrieve(wq, max_k)

    hits, latency = {}, {}
    for q in {q["id"]: q for q, _ in rag_todo}.values():
        t0 = time.perf_counter()
        hits[q["id"]] = retriever.retrieve(q["question"], max_k)
        latency[q["id"]] = round(time.perf_counter() - t0, 4)
    chunk_by_id = dict(retriever.by_id)

    # Free the embedding model before the LLM phase (16 GB machine; avoid swap).
    get_retriever.cache_clear()
    del retriever
    gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass
    print(f"Retrieval: {len(hits)} questions, top-{max_k}, "
          f"median {sorted(latency.values())[len(latency) // 2] * 1000:.0f} ms; embedding model unloaded", flush=True)
    return {qid: (h, latency[qid]) for qid, h in hits.items()}, chunk_by_id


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

    if cfg.get("loop_order", "question") == "strategy":
        pairs = [(q, s) for s in cfg["strategies"] for q in questions]
    else:
        pairs = [(q, s) for q in questions for s in cfg["strategies"]]
    todo = [(q, s) for q, s in pairs if (q["id"], s, model) not in done]
    print(f"Run {cfg['name']}: model={model}, {len(questions)} questions x {len(cfg['strategies'])} strategies "
          f"({cfg.get('loop_order', 'question')}-major); {len(todo)} to do, {len(pairs) - len(todo)} already done",
          flush=True)
    if not todo:
        return

    # Phase 1: retrieval, then free the embedding model.
    retrieved, chunk_by_id = retrieval_phase(cfg, todo)
    full_corpus = build_context(load_corpus()) if any(s == "long_context" for _, s in todo) else None
    count_tokens = PromptCounter(cfg["tokenizer"])

    # Phase 2: LLM warm-up (not recorded).
    client = ollama.Client(host=args.host)
    t0 = time.perf_counter()
    client.chat(model=model, messages=[{"role": "user", "content": LLM_WARMUP_PROMPT}], think=cfg["think"],
                options=options, keep_alive=cfg.get("keep_alive"))
    print(f"LLM warm-up: {time.perf_counter() - t0:.1f}s", flush=True)

    # Phase 3: timed calls.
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
            "prompt_tokens_counted": None,
            "token_count_match": None,
            "eval_count": None,
            "latency_s": None,
            "compute_latency_s": None,
            "retrieval_latency_s": 0.0,
            "llm_latency_s": None,
            "load_s": None,
            "prompt_eval_s": None,
            "eval_s": None,
            "prompt_eval_tok_per_s": None,
            "cold_start": cold_start,
            "cache_hit": None,
            "done_reason": None,
            "truncation_risk": None,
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
                hits, retr_s = retrieved[q["id"]]
                hits = hits[:k]
                row["retrieval_latency_s"] = retr_s
                row["context"] = "retrieved"
                row["chunk_ids"] = [cid for cid, _ in hits]
                row["retrieval_scores"] = [round(s, 4) for _, s in hits]
                prompt = build_prompt(cfg, q["question"], format_chunks([chunk_by_id[c] for c in row["chunk_ids"]]))
            row["prompt_tokens_counted"] = count_tokens(prompt)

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
            row["token_count_match"] = resp.prompt_eval_count == row["prompt_tokens_counted"]
            row["eval_count"] = resp.eval_count
            row["done_reason"] = resp.done_reason
            row["load_s"] = ns_to_s(resp.load_duration)
            row["prompt_eval_s"] = ns_to_s(resp.prompt_eval_duration)
            row["eval_s"] = ns_to_s(resp.eval_duration)
            row["compute_latency_s"] = round(
                row["retrieval_latency_s"] + (row["prompt_eval_s"] or 0) + (row["eval_s"] or 0), 3)
            if resp.prompt_eval_duration:
                row["prompt_eval_tok_per_s"] = round(resp.prompt_eval_count / (resp.prompt_eval_duration / 1e9), 1)
                row["cache_hit"] = row["prompt_eval_tok_per_s"] > CACHE_HIT_TOK_PER_S
            row["truncation_risk"] = (resp.prompt_eval_count or 0) + options["num_predict"] > options["num_ctx"]
            row["thinking_leaked"] = bool(resp.message.thinking) or "</think>" in (resp.message.content or "")
        except Exception as e:  # keep going; the row records the failure and is retried on resume
            row["error"] = f"{type(e).__name__}: {e}"
        row["latency_s"] = round(time.perf_counter() - t_start, 3)

        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

        status = row["error"] or (
            f"in={row['prompt_eval_count']} (counted {row['prompt_tokens_counted']}) out={row['eval_count']} "
            f"{row['latency_s']}s (compute {row['compute_latency_s']}s, {row['prompt_eval_tok_per_s']} tok/s)"
            + (" TOKEN MISMATCH" if row["token_count_match"] is False else "")
            + (" CUT-OFF" if row["done_reason"] == "length" else "")
            + (" TRUNCATION RISK" if row["truncation_risk"] else "")
            + (" CACHE HIT" if row["cache_hit"] else "")
            + (" THINKING LEAKED" if row["thinking_leaked"] else "")
        )
        print(f"[{n}/{len(todo)}] {strategy:<13} {q['id']} {status}", flush=True)

    print(f"Results -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
