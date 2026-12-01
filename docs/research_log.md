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

### Step 7 checklist and answer review (2026-11-30)

**Checklist**
- **Rows:** 20 (5 questions × 4 strategies), 0 errors.
- **Input tokens:**
  - long_context: 27,818–27,908, the full corpus with no truncation.
  - closed_book: 47–137.
  - rag_k3: 429–1,159 (avg 884) and rag_k5: 975–1,639 (avg 1,461), about 30% below the expected ~1.2K/2K. The expectation assumed 400-token chunks, but v2 chunks average 258 tokens (median 292). The sum of each prompt's chunk tokens matches the counts. Not a bug.

**All 20 answers read by hand**

| Question | closed_book | long_context | rag_k3 | rag_k5 |
|---|---|---|---|---|
| q01 | ❌ invents defaults | ✅ | ✅ | ✅ |
| q13 | partly right (httpx logger only) | ✅ | ✅ | ✅ |
| q18 | ~✅ main claims, vague on how | ⚠️ wrongly says the docs don't confirm HTTPS_PROXY is auto | "I don't know" (no evidence retrieved) | ❌ "I don't know" despite getting the SSL chunk |
| q28 | ✅ (question gives the answer away) | ✅ | ✅ | ✅ with a mid-answer "Wait — correction" |
| q37 | "I don't know" | ⚠️ 1 of 5 facts, then 23 unrelated items, cut off | ❌ "I don't know" despite getting the logging chunk | ⚠️ finds the logging fact, then dismisses it |

- **Do RAG answers use the chunks?** Yes. When they answer, they quote chunk text almost word for word (the q01 defaults, the q28 rules). The q01 rag_k3 answer's "or AsyncClient" comes from another retrieved chunk (`http2.md#001`).

**Findings to act on before the full run**
1. **RAG refuses all or nothing.** In 2 of 10 RAG answers the model had part of the evidence and still answered only "I don't know":
   - q18 rag_k5 had `advanced/ssl.md#002` with the SSL_CERT_FILE answer.
   - q37 rag_k3 had `logging.md#004` with the logging-format fact.

   The instruction "If it isn't there, say 'I don't know'" seems to push the model to all-or-nothing on multi-part questions. Options: keep the prompt and record this as a RAG behaviour, or add "If only part of the answer is there, give that part and say what is missing". The second would apply to every strategy, keeping one shared template.
2. **Closed-book knows some answers.** On q18 the model knew, without docs, that HTTPS_PROXY is honoured and SSL_CERT_FILE isn't: HTTPX is likely in its training data.
   - Closed-book results: 2 right, 1 partly right, 1 wrong, 1 "I don't know".
   - The full run's closed_book scores are the baseline for this. A question counts as testing the docs only where closed_book fails.
3. **q28 gives its own answer away.** The question lists the whole mounts table, so it can be solved by reasoning alone. Closed-book got it fully right. Reword it to refer only to "the docs' Complex configuration example" without listing the mappings, or mark it as answerable without docs.
4. **Answers that correct themselves.** q28 rag_k5 first says "No proxy is used" for (d), then corrects itself. Scoring needs to judge the final answer, or penalise contradictions consistently.
5. **Long context runs away on global questions.** q37 long_context drifted into a list until the 1,024-token limit (`done_reason=length`). Keep the cap; track cut-offs per strategy in the full run.

**Status:** Step 7 is done as a pipeline. Findings 1 and 3 should be decided before the overnight full run, because they change prompts or questions.

---

## 2026-11-30: Step 8, protocol locked for full_v1

**Fixes before locking**
1. **The cut-off row was q37 long_context.** It stopped at `num_predict`=1024, but the cause was a greedy-decoding loop: 24 numbered items, with items 15–24 repeating one template and containing duplicates. `num_predict` is now **2048 for all strategies**; the largest prompt plus 2048 is 29,945 tokens, under 32,768. Cut-offs remain a tracked outcome.
2. **Retrieval:** v2 (section merging) is confirmed for the full run.
3. **Independent token count.** Each prompt is counted with the `Qwen/Qwen3-4B-Instruct-2507` tokenizer, chat template included. It matched Ollama's `prompt_eval_count` exactly on all 20 smoke rows.
   - Rows now carry `prompt_tokens_counted`, `token_count_match`, `prompt_eval_tok_per_s` and `cache_hit` (true above 1000 tok/s).
4. **Warm-ups.**
   - The embedding model gets 3 warm-up queries. All retrievals are then done up front (timed, 14 ms median), and the embedding model is unloaded to free RAM.
   - One untimed LLM warm-up call happens before the first timed call.
   - The model is still unloaded before every call, which is essential now that runs are grouped by strategy.

**Decisions**
- **Prompt:** the partial-answer sentence was added to both instructions. This targets the all-or-nothing "I don't know" seen in the smoke test.
- **q28:** reworded so it no longer lists the routing table. The result is question set `pilot_v1.1` (only q28 changed). It validates, all evidence quotes still match, and the retrieval numbers are unchanged (q28 R@5 = 0.80 either way). `retrieval_v2.json` now points at v1.1.
- **Scoring:** a `qwen3:8b` judge (correct / partial / incorrect / idk) plus a blind human audit of 40 answers.
- **Strategy order:** closed_book → rag_k1/3/5/10 → long_context, so the fast strategies finish first if the overnight run is interrupted. All calls start cold, so the order doesn't affect the results.

**Protocol:** `docs/protocol.md`, committed before the run. **Expected duration:** about 6–10 h, roughly 1.5 h for the non-LC strategies and 4.5–9 h for 40 long-context calls.

---

## 2026-11-30: Step 9, full_v1 run and judging

**Run:** `results/full_v1.jsonl` has 240 rows (40 questions × 6 strategies). Validity checks: 0 errors, 0 cache hits, 0 token-count mismatches, 0 cut-offs and no truncation risk. Long-context calls took about 6.4 min each when cold (prompt reading at about 79 tok/s).

**Scoring tools**
- `src/judge.py`: `qwen3:8b` grades each answer (`think=false`, temperature 0). Output is forced into JSON with `reason` written before `label`. The judge sees only the question, the reference and the answer, never the strategy or the docs. It uses the protocol's rubric, with "abstained" standing for the protocol's "idk".
- `src/manual_sample.py`: exports `results/manual_review.csv` with 40 answers (seed 42, 6–7 per strategy, 26 different questions). The strategy and judge label are hidden; the key is in `manual_review_key.csv`.
- `src/analyze.py`: agreement with the judge, accuracy tables, contamination list and `results/accuracy_vs_tokens.png`.

**Judge results (provisional: the human audit is still pending)**

| strategy | accuracy | C/P/I/A | avg in tok | avg compute s |
|---|---|---|---|---|
| closed_book | 0.375 | 5/20/9/6 | 79 | 15.3 |
| rag_k1 | 0.550 | 17/10/5/8 | 400 | 12.8 |
| rag_k3 | 0.750 | 25/10/2/3 | 972 | 17.6 |
| rag_k5 | 0.787 | 29/5/5/1 | 1,562 | 22.2 |
| rag_k10 | 0.850 | 30/8/1/1 | 3,035 | 34.8 |
| long_context | 0.850 | 30/8/2/0 | 27,850 | 384.0 |

Accuracy by type (factual / multi_doc / reasoning / global):
- LC: 0.97 / 0.85 / 0.75 / 0.71
- rag_k10: 0.97 / 0.95 / 0.81 / 0.50
- rag_k5: 1.00 / 0.75 / 0.88 / 0.29
- rag_k3: 0.93 / 0.80 / 0.75 / 0.29
- rag_k1: 0.77 / 0.30 / 0.69 / 0.29
- closed_book: 0.20 / 0.60 / 0.50 / 0.29

**Hypotheses (judge scores, not yet audited)**
- **H1: supported for k=3 and k=5.** On factual questions, rag_k3 scored 0.93 vs LC's 0.97 with 28× fewer tokens. rag_k10 uses only 9.3× fewer tokens, short of the 10× bar.
- **H2: supported for global, not for multi_doc.** LC led on global (0.71 vs at most 0.50). On multi_doc, rag_k10 (0.95) beat LC (0.85), a difference of one question.
- **H3: mostly supported.** k1 is clearly worst, but accuracy was still rising from k5 to k10 (0.79 to 0.85).
- **H4: supported.** closed_book was lowest at 0.375.

**Observations**
- **Possible contamination:** closed_book was fully correct on q19, q22, q23, q26 and q29 (HTTP/2, Client vs Session, timeouts, client merging).
- **Lenient judge?** closed_book got 20 partials, which suggests the judge may be lenient on partial credit. The audit will show.
- **One chunk can hurt:** on multi_doc, closed_book (0.60) beat rag_k1 (0.30). A single chunk appears to override what the model already knows.
- **Small samples:** global n=7, so one question moves that type by 14 points.

**Next:** hand-grade `results/manual_review.csv`, then re-run `src/analyze.py full_v1` to check agreement against the protocol's 75% threshold.

---

## 2026-12-01: Step 9 audit, AI second grader (protocol deviation)

**Deviation.** The protocol calls for a *human* audit of 40 judge labels. The user didn't have time to grade, so Claude (the AI assistant on this project) graded the 40 sampled answers instead.
- **Blind grading:** Claude saw only the question, reference and answer. It did not open `manual_review_key.csv` or the judge's labels until all 40 grades were written.
- **Where the grades are:** the `claude_label` and `claude_reason` columns of `results/manual_review.csv`. `my_label` stays empty for a future human audit.
- **Not independent:** the same assistant wrote the questions and reference answers. This is an AI-vs-AI check, **not** the protocol's human audit, and it must be reported that way.

**Agreement with the qwen3:8b judge (n = 40)**
- **Exact agreement 75%:** exactly at the protocol's ≥ 75% bar. Cohen's kappa = 0.60.
- **Confusion matrix** (rows = Claude, columns = judge; correct / partial / incorrect / abstained):
  - correct: 20 / 1 / 0 / 0
  - partial: 1 / 2 / 0 / 0
  - incorrect: 2 / 6 / 6 / 0
  - abstained: 0 / 0 / 0 / 2
- **The judge is lenient.** In 8 of the 10 disagreements it graded higher than Claude:
  - incorrect → partial (6): s13, s14, s18, s29, s32, s38. Example: s32 is a closed_book answer about Express.js.
  - incorrect → correct (2): s05 (long_context, leaves `RequestError` out of the hierarchy) and s25 (rag_k10, claims `HTTPS_PROXY` is not picked up).
  - Claude graded higher on only two: s22 (rag_k1, partial vs correct) and s39 (long_context, correct vs partial).
- **Average score on the sample:** judge 0.69, Claude 0.56. The judge's accuracy figures are probably inflated by about 10–15 points, mostly through partial credit.

**Robustness check.** Counting fully correct answers only, the order stays the same:
- closed_book 0.13, rag_k1 0.43, rag_k3 0.63, rag_k5 0.73, rag_k10 0.75, long_context 0.75.
- The main conclusions don't change: rag_k10 ties long context at about 9× fewer tokens, and global questions favour long context. Absolute levels and closed_book's partial credit should be read with caution.

**Code:** `src/analyze.py` now reports each audit column separately, labelling `claude_label` as "AI second grader (NOT a human audit)".

**Still open:** a human grading at least the 10 disagreements (s05, s13, s14, s18, s22, s25, s29, s32, s38, s39) would turn this into a real human check.
