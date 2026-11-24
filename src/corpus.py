"""Load the cleaned HTTPX docs corpus for long-context prompting.

Cleaning lives in preprocess.py, so long-context and RAG runs see exactly the
same text. The corpus file list comes from docs/corpus_inventory.md.
"""

from __future__ import annotations

from pathlib import Path

from corpus_stats import DEFAULT_DOCS_DIR
from preprocess import clean, corpus_files


def load_corpus(docs_dir: Path = DEFAULT_DOCS_DIR) -> list[tuple[str, str]]:
    """Return [(relative_path, cleaned_text)] for every corpus file, sorted by path."""
    return [(rel, clean((docs_dir / rel).read_text(encoding="utf-8"))) for rel in corpus_files(docs_dir)]


def build_context(docs: list[tuple[str, str]]) -> str:
    """Join documents into one long-context block, each wrapped with its path."""
    return "\n\n".join(f'<document path="{rel}">\n{text}</document>' for rel, text in docs)
