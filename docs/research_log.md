# Research Log

Running notes on decisions, results and open questions. Newest entries go at the bottom.

---

## 2026-11-23: Setup (Steps 1–5, summary)

- **Corpus:** HTTPX docs at tag `0.28.1`, 21 Markdown files, about 27.9k cl100k tokens. `code_of_conduct.md` and `contributing.md` are excluded. See `docs/corpus_inventory.md`.
- **Questions:** `data/questions/pilot_v1.jsonl` has 40 questions: 15 factual, 10 multi_doc, 8 reasoning, 7 global. Evidence is stored as `{file, quote}` objects and checked word for word by `src/validate_questions.py`.
- **Models:** local only via Ollama, `qwen3:4b-instruct-2507-q4_K_M` and `qwen3:8b`.
  - Plain `qwen3:4b` is the Thinking-2507 build. It ignores `think=False` and leaks its reasoning into the answer, so it was replaced.
- **Long-context feasibility** (q01, full corpus, `num_ctx=32768`):

  | Model | Prompt tokens | Total latency | Correct |
  |---|---:|---:|---|
  | 4B instruct | 27,902 | 434 s | Yes |
  | 8B | 27,910 | 510 s | Yes |

  - The prompt fits with about 3.8k tokens to spare.
  - About 90% of the latency is reading the prompt (roughly 60–115 tokens/s on an M3 with 16 GB).

---

## 2026-11-24: Step 6, retriever only (no LLM)

### Setup
- **Cleaning:** `src/preprocess.py` writes `data/processed/docs/`. The long-context loader uses the same cleaning, so both methods see identical text.
- **Chunking:** `src/chunk.py` splits at headings, then packs lines into chunks of up to 400 cl100k tokens with about 50 tokens of overlap. `#` lines inside code fences don't count as headings, and empty headings are attached to the next section.
- **Retriever:** `src/retriever.py` uses `BAAI/bge-small-en-v1.5`.
  - Vectors are normalised and searched by cosine similarity in numpy.
  - Questions get BGE's query instruction prefix.
  - Each chunk is embedded with its `file | heading` header.
- **Relevance:** a chunk is relevant if it comes from an evidence quote's file and contains that quote.
- **Metrics:** Recall@k is the share of a question's evidence quotes found in the top k. Hit@k means at least one relevant chunk is in the top k. MRR is based on the rank of the first relevant chunk.

### Chunk count check
- **Problem:** v1 produced **177 chunks**, against the 70–120 expected for about 28k tokens.
  - The overlap isn't the cause: it adds only about 400 tokens in total.
  - The cause is that the docs have many short sections. 68 chunks were under 100 tokens, and the median was 124.
- **Fix:** v2 (`experiments/retrieval_v2.json`) turns on `merge_sections`, which joins neighbouring short sections of the same file up to 400 tokens. Heading lines stay in the text. This gives **109 chunks**, with a median of 292 tokens.
- **v1 is unchanged:** `merge_sections` is `false` in v1, which still produces byte-identical chunks.

### Results (40 questions)

| Config | Type | R@1 | R@3 | R@5 | R@10 | MRR |
|---|---|---:|---:|---:|---:|---:|
| v1 (177 chunks) | overall | 0.50 | 0.71 | 0.76 | 0.84 | 0.82 |
| v2 (109 chunks) | overall | 0.49 | 0.72 | **0.80** | 0.86 | 0.84 |
| v2 | factual | 0.80 | 1.00 | **1.00** | 1.00 | 0.91 |
| v2 | multi_doc | 0.27 | 0.63 | 0.74 | 0.76 | 0.75 |
| v2 | reasoning | 0.48 | 0.60 | 0.85 | 1.00 | 0.80 |
| v2 | global | 0.15 | 0.38 | **0.41** | 0.53 | 0.83 |

- **Every evidence quote matches at least one chunk** in both v1 and v2, so cleaning and chunking didn't break any quote.
- **Comparing at equal text size:** v2's top-5 is about 1.3k tokens of text and v1's top-10 is about 1.6k. At that budget they're about even (overall R 0.80 vs 0.84). v2's gain at a fixed k partly comes from larger chunks.
- **Decision:** v2 becomes the default configuration (`src/config.py`). Reasons: a sensible chunk count, whole topics kept together, better MRR, and equal or better recall at k ≥ 5. Weak spot: reasoning at k=3 drops from 0.79 to 0.60.

### Early finding: long context should win on global questions
- **Global recall stays low:** at most 0.41 at k=5 and 0.53 at k=10, even with the larger chunks. Global questions need facts spread across 4–6 files, and no single chunk looks like "summarise X across the docs".
- **Multi_doc is only partly covered:** the retriever always finds one of the needed files (Hit@5 = 1.0), but covers only about 74% of the evidence.
- **Factual is solved:** at k=3, so RAG should match long context there at about 1/20th of the prompt size.
- **Hypothesis for the generation step:** RAG ≈ LC on factual questions, much faster. LC > RAG on global and multi_doc questions.

### Hand spot-check (v2, top 3 chunks)
- **q04 (factual, transport retries): answerable.** The #1 chunk has the full answer.
- **q18 (multi_doc, HTTPS_PROXY vs SSL_CERT_FILE): not answerable from the top 3.**
  - All three are general proxy chunks. The env-var chunk is at #5 and the SSL chunk isn't in the top 10.
  - The embedding matched the general topic ("proxy") and missed the specific names in the question.
  - Worth testing hybrid search (BM25 + dense) to catch exact names.
- **q37 (global, unstable or deprecated features): not answerable.** Only 1 of 5 facts is in the top 3 (logging format); #2 is a 62-token code fragment.

### Known issues / next iteration
1. **Chunks starting mid-code.** Overlap can carry the tail of a code block into the next chunk, e.g. `troubleshooting.md#001` starts with `}` and a closing fence, and `logging.md#004` starts mid-dict. Possible fixes: don't overlap across code fences, or re-open the fence when a chunk starts inside one.
2. **Leftover image caption.** The `<figcaption>` text in `advanced/proxies.md` survives cleaning as an indented caption line. Drop figcaption text when its image is dropped.
3. **Misleading headings in v2.** A merged chunk's `heading` is its first section's path, e.g. "Troubleshooting" for a chunk about a specific proxy error. Consider listing every heading inside the chunk.
4. **Exact names.** Questions that name specific identifiers (env vars, class names) may benefit from hybrid or keyword retrieval.

---

## 2026-11-25: Step 7, answer pipeline + smoke test

### Setup
- **Runner:** `src/run_experiment.py <run>` reads `experiments/<run>.json` and appends one row per (question, strategy) to `results/<run>.jsonl`.
  - **Strategies:** `closed_book`, `long_context` (the full cleaned corpus, about 27.8k Qwen tokens), `rag_k3` and `rag_k5` (retrieval_v2 chunks, best first).
  - **Resumable:** rows that already succeeded are skipped and rows that errored are retried. `summarize.py` uses the latest row for each key.
- **Model:** `qwen3:4b-instruct-2507-q4_K_M`, with `num_ctx=32768`, `temperature=0`, `seed=42`, `think=false` and `num_predict=1024`. Why this model:
  - It was trained for a 262k context, against 40k for the original `qwen3:8b`, so our 28k prompt is well within its range.
  - On the Step 5 test question it stayed closer to the docs. The 8B added a `keepalive_expiry=30` example that isn't in the docs.
  - It's faster.
  - Caveat: this rests on a single question (n=1).
- **Prompt:** documents first, then *"Answer using only the documentation above. If it isn't there, say 'I don't know'."*, then the question. `closed_book` uses *"Answer the question below. If you don't know, say 'I don't know'."* with no documents.
- **Smoke set** (`experiments/smoke.json`): q01 and q13 (factual), q18 (multi_doc), q28 (reasoning), q37 (global).

### Finding: Ollama prompt caching invalidates latency numbers
- **What happens:** Ollama keeps the processed prompt (KV cache) and reuses any shared prefix, but `prompt_eval_count` still reports the full prompt size.
- **Measured:** the same 27,822-token long-context prompt took 234 s cold and **0.09 s** when repeated.
- **Ordering didn't help:** running question by question (so long-context calls never come back to back) didn't stop it. In the first smoke attempt, long-context calls after the first took 38–211 s instead of about 300 s. rag_k5 also reused the cached work for rag_k3's chunks, which are its first 3 chunks.
- **Fix:**
  - `cold_start: true` unloads the model before every call. Reloading takes about 2–3 s, recorded separately as `load_s`.
  - Rows now store Ollama's `load_s`, `prompt_eval_s` and `eval_s`, plus `compute_latency_s` (retrieval + prompt reading + generation).
  - `possible_cache_hit` flags any prompt read faster than 1000 tok/s. Measured speeds were 119–333 tok/s cold and about 1800 tok/s or more warm.
- **The cache-affected first attempt was thrown away.** The committed `results/smoke.jsonl` is from the cold-start rerun: no cache flags, no errors.
- **Implication:** a long-context deployment with a static corpus could cache the doc prefix and answer in seconds. That's a real advantage of long context, but it would need its own warm-cache experiment, measured separately.

### Smoke results (cold start, 5 questions)

| Strategy | Avg input tokens | Avg output tokens | Avg compute time | Errors |
|---|---:|---:|---:|---:|
| closed_book | 70 | 227 | 18.7 s | 0 |
| long_context | 27,841 | 355 | 580 s | 0 |
| rag_k3 | 884 | 101 | 11.9 s | 0 |
| rag_k5 | 1,461 | 137 | 17.1 s | 0 |

- **Speed:** RAG used about 20–30 times fewer input tokens and was about 35–50 times faster than long context.
- **Answer quality.** This is an eyeball check only; there's no scoring yet.

  | Question | closed_book | long_context | rag_k3 | rag_k5 |
  |---|---|---|---|---|
  | q01 | ❌ invents defaults | ✅ | ✅ | ✅ |
  | q13 | partly right | ✅ | ✅ | ✅ |
  | q18 | ~✅ from general knowledge | ❌ says HTTPS_PROXY isn't picked up | "I don't know" | "I don't know" |
  | q28 | ✅ | ✅ | ✅ | ✅ |
  | q37 | "I don't know" | ⚠️ drifts into a 24-item list, cut off at 1,024 tokens | "I don't know" | 1 of 5 facts |

  - On q18, both RAG strategies said "I don't know", which is honest: retrieval missed the evidence, as the Step 6 spot-check predicted.
- **First signs:**
  - RAG's "I don't know" holds up when retrieval misses.
  - Long context can go wrong on global questions, both by drifting and by errors on multi_doc.
  - Closed-book invents specific values, which shows the questions do need the docs.

### Latency is noisy on this machine
- **Hardware:** MacBook Air M3 (Mac15,12), fanless, 16 GB RAM.
- **During the run:** 7.6 of 9.2 GB swap was in use and only 21% of memory was free. The 4B model needs about 2.5 GB of weights plus about 4.8 GB of KV cache at a 32k context.
- **Effect:** cold long-context prompt reading varied from 35 to 93 tok/s across the five questions (321–814 s wall time).
- **Treat token counts as the stable cost measure** and latency as approximate.
- **For timing runs:**
  - Close other apps.
  - Consider `OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0`. This halves the KV cache memory but changes the numerics slightly.
  - Consider computing all retrievals first and unloading the embedding model before the LLM calls.

### Next
- **Full run:** all 40 questions × 4 strategies. Estimated at about 7 hours, so overnight; it can resume if interrupted.
- **Answer scoring:** for example, an LLM judge plus a check against the reference answers.
- **Watch:** answers cut off at `num_predict` on global questions with long context.
