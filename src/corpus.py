"""Load and lightly clean the HTTPX docs corpus.

Cleaning is deliberately conservative, removing only markup that carries no
documentation text:
  * layout HTML tags (p, img, h1, div, a, em, figcaption, code, br); the text
    inside them is kept
  * Markdown image embeds: ![alt](path)
  * HTML comments
  * mkdocstrings directives (`::: httpx.X` plus their indented `:docstring:` /
    `:members:` option lines). These are filled in from source code when
    the docs site is built, so they hold no text in the raw Markdown
  * runs of 3+ blank lines, collapsed to one blank line

Code blocks, admonitions (`!!! note`) and all prose are kept as-is.
"""

from __future__ import annotations

import re
from pathlib import Path

from corpus_stats import DEFAULT_DOCS_DIR, EXCLUDED

_HTML_TAG = re.compile(r"</?(?:p|img|h1|div|a|em|figcaption|code|br)\b[^>]*>", re.IGNORECASE)
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_DIRECTIVE = re.compile(r"^::: \S+\n(?:[ \t]+:[a-z_]+:.*\n?)*", re.MULTILINE)
_BLANKS = re.compile(r"\n{3,}")


def clean(text: str) -> str:
    text = _COMMENT.sub("", text)
    text = _DIRECTIVE.sub("", text)
    text = _IMAGE.sub("", text)
    text = _HTML_TAG.sub("", text)
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return _BLANKS.sub("\n\n", text).strip() + "\n"


def load_corpus(docs_dir: Path = DEFAULT_DOCS_DIR) -> list[tuple[str, str]]:
    """Return [(relative_path, cleaned_text)] for every included .md file, sorted by path."""
    files = sorted(docs_dir.rglob("*.md"), key=lambda p: p.relative_to(docs_dir).as_posix().lower())
    out = []
    for path in files:
        rel = path.relative_to(docs_dir).as_posix()
        if rel not in EXCLUDED:
            out.append((rel, clean(path.read_text(encoding="utf-8"))))
    return out


def build_context(docs: list[tuple[str, str]]) -> str:
    """Join documents into one long-context block, each wrapped with its path."""
    return "\n\n".join(f'<document path="{rel}">\n{text}</document>' for rel, text in docs)
