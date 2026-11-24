"""Clean the HTTPX docs corpus into data/processed/docs/.

Usage:
    python src/preprocess.py [--config experiments/retrieval_v1.json]

The list of corpus files comes from the "Files included" table in
docs/corpus_inventory.md. It is cross-checked against corpus_stats.EXCLUDED
so the two can't silently drift apart.

Cleaning (shared with the long-context pipeline through corpus.load_corpus):
  * drop HTML comments
  * drop mkdocstrings directives (`::: httpx.X` plus indented `:option:` lines).
    These are filled in from source code when the docs site is built and
    hold no text in the raw Markdown
  * drop Markdown image embeds ![alt](path)
  * drop layout HTML tags (p, img, h1, div, a, em, figcaption, code, br),
    keeping the text inside them
  * MkDocs admonitions: drop the `!!! type` marker, keep a custom quoted title
    as plain text, and un-indent the body so it reads as a normal paragraph
  * code blocks are kept as-is; runs of blank lines collapse to one
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from config import ROOT, load_config
from corpus_stats import DEFAULT_DOCS_DIR, EXCLUDED

INVENTORY = ROOT / "docs" / "corpus_inventory.md"

_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_DIRECTIVE = re.compile(r"^::: \S+\n(?:[ \t]+:[a-z_]+:.*\n?)*", re.MULTILINE)
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_HTML_TAG = re.compile(r"</?(?:p|img|h1|div|a|em|figcaption|code|br)\b[^>]*>", re.IGNORECASE)
_ADMONITION = re.compile(r'^!!!\s+\w+(?:\s+"([^"]*)")?\s*$')
_BLANKS = re.compile(r"\n{3,}")


def _unwrap_admonitions(text: str) -> str:
    out: list[str] = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        m = _ADMONITION.match(lines[i])
        if not m:
            out.append(lines[i])
            i += 1
            continue
        if m.group(1):  # keep a custom title such as "TL;DR" or "Gotcha"
            out.append(m.group(1))
        i += 1
        # Body: lines indented by 4 spaces (or a tab), plus blank lines between them.
        while i < len(lines) and (lines[i].startswith(("    ", "\t")) or not lines[i].strip()):
            if not lines[i].strip():
                # A blank line only belongs to the body if more body follows.
                j = i
                while j < len(lines) and not lines[j].strip():
                    j += 1
                if j >= len(lines) or not lines[j].startswith(("    ", "\t")):
                    break
            out.append(lines[i][4:] if lines[i].startswith("    ") else lines[i].lstrip("\t"))
            i += 1
    return "\n".join(out)


def strip_markup(text: str) -> str:
    """Inline cleaning, safe to apply to short snippets such as evidence quotes."""
    text = _COMMENT.sub("", text)
    text = _IMAGE.sub("", text)
    return _HTML_TAG.sub("", text)


def clean(text: str) -> str:
    """Full document cleaning."""
    text = _COMMENT.sub("", text)
    text = _DIRECTIVE.sub("", text)
    text = _unwrap_admonitions(text)
    text = strip_markup(text)
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return _BLANKS.sub("\n\n", text).strip() + "\n"


def corpus_files(docs_dir: Path = DEFAULT_DOCS_DIR) -> list[str]:
    """Included files from the inventory table, checked against the docs dir and EXCLUDED."""
    inv = INVENTORY.read_text(encoding="utf-8")
    section = inv.split("## Files included", 1)[1].split("\n## ", 1)[0]
    files = re.findall(r"^\| `([^`]+\.md)` \|", section, re.MULTILINE)
    if not files:
        sys.exit(f"No files found in the 'Files included' table of {INVENTORY}")

    on_disk = {p.relative_to(docs_dir).as_posix() for p in docs_dir.rglob("*.md")}
    missing = sorted(set(files) - on_disk)
    if missing:
        sys.exit(f"Inventory lists files not in {docs_dir}: {missing}")
    expected = on_disk - EXCLUDED
    if set(files) != expected:
        sys.exit(
            "Inventory and corpus_stats.EXCLUDED disagree.\n"
            f"  only in inventory: {sorted(set(files) - expected)}\n"
            f"  only in docs dir minus EXCLUDED: {sorted(expected - set(files))}"
        )
    return sorted(files, key=str.lower)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    out_dir = load_config(args.config)["paths"]["processed_docs"]

    files = corpus_files()
    for rel in files:
        dest = out_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(clean((DEFAULT_DOCS_DIR / rel).read_text(encoding="utf-8")), encoding="utf-8")
    print(f"Cleaned {len(files)} files -> {out_dir.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
