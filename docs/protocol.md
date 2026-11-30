# Protocol: full_v1 (locked 2026-11-30, before the run)

**Research question.** On a fixed technical documentation corpus (~28k tokens), how does a small local model answer when given (a) the whole corpus in context (long context, LC) versus (b) only the top-k retrieved chunks (RAG)? The comparison covers answer correctness, cost and latency, and how both vary by question type.

## Hypotheses (pre-registered)
- **H1:** on **factual** questions, RAG (k ≥ 3) is about as correct as LC (within 10 points) while using ≥ 10× fewer input tokens and ≥ 10× less compute time.
- **H2:** on **global** and **multi_doc** questions, LC is more correct than every RAG setting, because retrieval recall is low there (Step 6: global R@5 = 0.41, multi_doc R@5 = 0.74).
- **H3:** RAG correctness rises with k and levels off by k=5–10. rag_k1 is clearly worst.
- **H4:** closed_book is the lowest-scoring strategy overall. Questions it answers correctly are reported as possibly known from training data (see Limitations).

## Fixed inputs
| Item | Value |
|---|---|
| Corpus | HTTPX docs, tag `0.28.1`, commit `26d48e0634e6ee9cdc0533996db289ce4b430177`. 21 files (see `docs/corpus_inventory.md`), cleaned by `src/preprocess.py`. |
| Questions | `data/questions/pilot_v1.1.jsonl`: 40 questions (15 factual, 10 multi_doc, 8 reasoning, 7 global). Same as `pilot_v1` except q28, reworded so the question no longer gives away the routing table. |
| Model | `qwen3:4b-instruct-2507-q4_K_M` via Ollama 0.40.17 (Python client `ollama==0.6.3`), on a MacBook Air M3 with 16 GB RAM. |
| Settings | `num_ctx=32768`, `temperature=0`, `seed=42`, `num_predict=2048`, `think=false`. The model is unloaded before every call (cold start, no prompt-cache reuse). |
| Strategies | `closed_book`, `rag_k1`, `rag_k3`, `rag_k5`, `rag_k10`, `long_context`. Runs are grouped by strategy in that order, 240 rows in total. |
| Retrieval | `experiments/retrieval_v2.json`: heading-aware chunks, short sections merged, ≤ 400 cl100k tokens, 50-token overlap, 109 chunks. Embeddings from `BAAI/bge-small-en-v1.5` (normalised, BGE query prefix, `file \| heading` header), exact cosine search. Chunks are given best first. |
| Run config | `experiments/full_v1.json` → `results/full_v1.jsonl` (`src/run_experiment.py`) |

**Prompt template** (one user message; the same template for every document-based strategy):
```
<documentation>
<document path="…" [section="…"]>…</document> …
</documentation>

Answer using only the documentation above. If it isn't there, say 'I don't know'. If only part of the answer is there, give that part and say what is missing.

Question: {question}
```
`closed_book` uses: *"Answer the question below. If you don't know, say 'I don't know'. If you only know part of the answer, give that part and say what is missing.\n\nQuestion: {question}"*

## Metrics
- **Primary: correctness.**
  - **Judge:** a local LLM, `qwen3:8b` (a different model from the answerer), with `think=false` and `temperature=0`. It sees the question, the reference answer and the candidate answer. It does not see the docs or the strategy.
  - **Labels and scores:** **correct** (1: every key point of the reference is present, with no contradiction), **partial** (0.5: some key points, nothing wrong stated as fact), **incorrect** (0: a wrong claim, or key points missing without saying so), **idk** (0: "I don't know" with no substance).
  - **Reporting:** mean score per strategy, overall and by question type.
  - **Human audit:** a random sample of 40 answers (seed 42, stratified by strategy) is hand-graded blind to strategy and judge label. Agreement is reported. If exact agreement is below 75%, the judge scores are treated as unreliable and the human grades become the primary result for the sample.
- **Secondary:**
  - "I don't know" rate and partial rate
  - input tokens (Ollama's `prompt_eval_count`, cross-checked with an independent Qwen tokenizer count)
  - output tokens
  - compute latency (retrieval + prompt evaluation + generation, without model load)
  - cut-off rate (`done_reason=length`)
  - for RAG: retrieval Recall@k of the chunks given, and correctness split by whether the evidence was retrieved
- **Validity checks reported with the results:** 0 errors, 0 cache hits, 0 token-count mismatches, no truncation risk. Every long_context prompt is 27.8k–27.9k tokens.

## Known limitations
1. **Retrieval tuned on the test questions.** The retrieval config (v2 over v1) was chosen using the same 40 questions it is evaluated on, so the RAG results may be slightly optimistic.
2. **HTTPX may be in the model's training data.** closed_book answered part of q18 without docs in the smoke test. Correctness gains over closed_book are what measure the effect of the docs.
3. **The questions and reference answers were written by an AI assistant** from the docs and are not independently reviewed. There's one reference answer per question, and n is small (7 global, 8 reasoning), so per-type differences under about 20 points are not conclusive.
4. **One model, one quantisation, one greedy run.** Results may not carry over to larger models or to sampling.
5. **The judge is an LLM** with its own biases, which the audit only checks on a sample.
6. **Latency is noisy.** The machine is a fanless 16 GB laptop that swaps under a 32k context (cold long_context prompt reading ranged from 35 to 93 tok/s). Token counts are the stable cost measure. Prompt caching, which would favour LC in a real deployment, is disabled by design.
7. **Known chunking flaws.** Some chunks start mid-code-block, a leftover image caption remains, and merged chunks show only their first heading (see the research log, 2026-11-24).

## Changes after locking
Any change to the inputs above means a new run name (`full_v2`, …) and a note in `docs/research_log.md`. Analysis choices not listed here are reported as exploratory.
