# Corpus Inventory

## Source

| Field | Value |
|---|---|
| Project | HTTPX (Python HTTP client) |
| Repo URL | https://github.com/encode/httpx |
| Tag | `0.28.1` |
| Commit | `26d48e0634e6ee9cdc0533996db289ce4b430177` (2024-12-06) |
| License | BSD 3-Clause, © 2019 Encode OSS Ltd (`LICENSE.md` in repo root) |
| Local path | `data/raw/httpx/docs/` |
| Retrieved | 2026-11-23 via `git clone --depth 1 --branch 0.28.1` |

The BSD 3-Clause license allows redistribution and modification as long as the copyright notice is kept. The repo redistributes the cleaned docs (`data/processed/docs/`) and quotes from them, so a copy of the HTTPX license is kept in `data/HTTPX-LICENSE.md`.

## Files included (21 Markdown files)

Counts come from `python src/corpus_stats.py`. Tokens are counted with tiktoken 0.14.0 using the `cl100k_base` encoding. Claude uses a different tokenizer, so treat these as close approximations of Claude's token counts.

| File | Words | Tokens (cl100k) |
|---|---:|---:|
| `index.md` | 512 | 1119 |
| `quickstart.md` | 1841 | 3721 |
| `api.md` | 525 | 1183 |
| `async.md` | 789 | 1461 |
| `compatibility.md` | 1230 | 2163 |
| `environment_variables.md` | 224 | 499 |
| `exceptions.md` | 174 | 543 |
| `http2.md` | 384 | 606 |
| `logging.md` | 391 | 1244 |
| `third_party_packages.md` | 251 | 786 |
| `troubleshooting.md` | 246 | 534 |
| `advanced/authentication.md` | 980 | 1880 |
| `advanced/clients.md` | 1359 | 2639 |
| `advanced/event-hooks.md` | 311 | 554 |
| `advanced/extensions.md` | 1122 | 2279 |
| `advanced/proxies.md` | 464 | 836 |
| `advanced/resource-limits.md` | 76 | 146 |
| `advanced/ssl.md` | 459 | 924 |
| `advanced/text-encodings.md` | 506 | 767 |
| `advanced/timeouts.md` | 400 | 632 |
| `advanced/transports.md` | 1664 | 3357 |
| **Total** | **13,908** | **27,873** |

## Files excluded

| File(s) | Reason |
|---|---|
| `code_of_conduct.md` | Community governance text that says nothing about how to use the library. It would add noise to retrieval and long-context prompts. |
| `contributing.md` | Developer workflow (running tests, CI, releases). It isn't user-facing API documentation, and its CI and debugging content could be confused with `troubleshooting.md`. |
| `img/*` (8 PNG, 1 JPG, 2 GIF) | Binary images. The pipeline is text-only. |
| `css/custom.css` | Site styling, with no documentation content. |
| `overrides/partials/nav.html` | MkDocs theme template. |
| `CNAME` | GitHub Pages domain config. |
| Everything outside `docs/` (source code, tests, README, CHANGELOG) | Out of scope. The corpus is the published user documentation only. |

Including the two excluded Markdown files would bring the total to 23 files, 15,704 words and 30,781 tokens.

## Notes

- At ~28k tokens, the whole corpus fits in one long-context prompt. That makes a direct RAG vs long-context comparison possible without truncating anything.
- The docs are MkDocs Markdown and include admonitions (`!!! note`) and fenced code blocks. Decide whether to strip or keep this syntax before chunking.
