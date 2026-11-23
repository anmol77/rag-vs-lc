"""Word and token counts for the HTTPX docs corpus.

Usage:
    python src/corpus_stats.py [DOCS_DIR]

DOCS_DIR defaults to data/raw/httpx/docs. Token counts use tiktoken
(cl100k_base) when installed, otherwise an estimate of chars / 4.
Files listed in EXCLUDED are shown but left out of the corpus total
(see docs/corpus_inventory.md for why).
"""

from __future__ import annotations

import sys
from pathlib import Path

DEFAULT_DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "httpx" / "docs"

# Paths relative to DOCS_DIR that are not part of the corpus.
EXCLUDED = {"code_of_conduct.md", "contributing.md"}

try:
    import tiktoken

    _enc = tiktoken.get_encoding("cl100k_base")
    TOKEN_METHOD = "tiktoken cl100k_base"

    def count_tokens(text: str) -> int:
        return len(_enc.encode(text))

except ImportError:
    TOKEN_METHOD = "estimate (chars / 4)"

    def count_tokens(text: str) -> int:
        return round(len(text) / 4)


def main() -> None:
    docs_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DOCS_DIR
    if not docs_dir.is_dir():
        sys.exit(f"Docs directory not found: {docs_dir}")

    files = sorted(docs_dir.rglob("*.md"), key=lambda p: p.relative_to(docs_dir).as_posix().lower())
    rows = []
    for path in files:
        rel = path.relative_to(docs_dir).as_posix()
        text = path.read_text(encoding="utf-8")
        rows.append((rel, len(text.split()), count_tokens(text), rel in EXCLUDED))

    width = max(len(r[0]) for r in rows) + 2
    print(f"Corpus: {docs_dir}")
    print(f"Tokens: {TOKEN_METHOD}\n")
    print(f"{'file':<{width}}{'words':>8}{'tokens':>9}  note")
    print("-" * (width + 27))
    for rel, words, tokens, excluded in rows:
        note = "excluded" if excluded else ""
        print(f"{rel:<{width}}{words:>8}{tokens:>9}  {note}")
    print("-" * (width + 27))

    inc = [r for r in rows if not r[3]]
    print(f"{f'TOTAL corpus ({len(inc)} files)':<{width}}{sum(r[1] for r in inc):>8}{sum(r[2] for r in inc):>9}")
    print(f"{f'TOTAL all .md ({len(rows)} files)':<{width}}{sum(r[1] for r in rows):>8}{sum(r[2] for r in rows):>9}")


if __name__ == "__main__":
    main()
