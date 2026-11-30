# rag-vs-lc

Compares retrieval-augmented generation (RAG) with long-context (LC) prompting on a fixed corpus: the HTTPX 0.28.1 docs.

## Models: local only
- **Models:** Qwen3 4B and 8B, served by **Ollama** on `localhost:11434`.
  - **4B:** use the tag `qwen3:4b-instruct-2507-q4_K_M`. Do **not** use plain `qwen3:4b`: in Ollama that tag is Qwen3-4B-Thinking-2507, which always reasons and ignores `think=False`.
  - **8B:** `qwen3:8b`, the original hybrid Qwen3, where `think=False` works.
- **No paid or hosted APIs.** Don't add OpenAI, Anthropic or other cloud LLM or embedding calls. Everything runs on this machine (Apple M3, 16 GB RAM).
- **Every Ollama call must set:**
  - `num_ctx=32768`. Ollama's default context is much smaller and it **silently truncates** longer prompts.
  - `temperature=0`.
  - `think=False` (Qwen3 thinking mode off). Check outputs for a stray `</think>`: thinking-only builds ignore `think=False`.
- Use `keep_alive=0` between models so two models never share the 16 GB of RAM.
- **Prompt caching skews latency.** Ollama reuses the cached work from any shared prompt prefix, yet still reports the full `prompt_eval_count`. A repeated 27.8k-token prompt "evaluated" in 0.09 s instead of 234 s.
  - `run_experiment.py` therefore unloads the model before every call (`cold_start: true`).
  - It flags possible cache hits by read speed: anything above 1000 tok/s.
  - Compare runs with `compute_latency_s`, which leaves out model load time.
- **Latency is noisy on this machine.** It's a fanless MacBook Air M3 with 16 GB that swaps under a 32k context. Close other apps for timing runs. Treat token counts as the stable cost measure.

## Layout
- `data/raw/httpx/` is the HTTPX clone (git-ignored). The tag and commit are recorded in `docs/corpus_inventory.md`.
- `src/preprocess.py` holds the cleaning rules, used by RAG and LC alike, and writes `data/processed/docs/`. The corpus file list comes from the "Files included" table in `docs/corpus_inventory.md`.
- `src/corpus.py` loads the cleaned corpus for long-context prompts. The full corpus is about 27.9k Qwen tokens.
- **Retrieval pipeline:** `src/chunk.py` writes `data/processed/chunks.jsonl`, then `src/retriever.py` provides `retrieve(question, k)`, then `src/eval_retrieval.py` writes `results/retrieval_eval.jsonl`.
  - All retrieval settings (chunk size, overlap, section merging, embedding model, k values) live in `experiments/retrieval_v*.json`. For a new experiment, copy a config to a new version rather than changing code.
  - **Default:** `retrieval_v2`, which merges short sections and gives 109 chunks. `retrieval_v1`, with 177 chunks, is kept as a baseline. Each config writes to its own chunk, cache and result paths.
  - Embeddings come from `BAAI/bge-small-en-v1.5`, run locally through sentence-transformers. The vectors are cached in `data/processed/*.npz` (git-ignored).
- **Answer pipeline:** `src/run_experiment.py <run>` reads `experiments/<run>.json` and appends rows to `results/<run>.jsonl`.
  - Strategies: closed_book, long_context, rag_kN.
  - Resumable: finished rows are skipped and errored rows are retried.
  - `src/summarize.py --run <run>` prints the combined summary.
  - `experiments/smoke.json` runs 5 questions. `experiments/full_v1.json` is the locked full run.
- **`docs/protocol.md`** is the locked protocol for full_v1. Don't change its inputs. Create a new run name instead.
- **`docs/research_log.md`:** the running log of decisions and results. Add a dated entry after each step.
- `src/corpus_stats.py` gives word and token counts per file. Its `EXCLUDED` set defines which files are in the corpus.
- `data/questions/pilot_v1.1.jsonl` holds 40 questions and is the current set (`pilot_v1` differs only in q28). Evidence entries are `{file, quote}` objects. Check the file with `src/validate_questions.py`.
- `src/lc_feasibility.py` runs the long-context smoke test and appends results to `results/feasibility.jsonl`.

## Environment
- Use `.venv` (created with `python3 -m venv`, not conda): `.venv/bin/python src/<script>.py`.
- Add each new package to `requirements.txt` with a pinned version, and refresh `requirements-lock.txt` with `pip freeze`.
