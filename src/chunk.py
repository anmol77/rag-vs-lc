"""Split the cleaned docs into heading-aware, token-limited chunks.

Usage:
    python src/chunk.py [--config experiments/retrieval_v1.json]

1. Each document is split into sections at Markdown headings. `#` lines
   inside ``` code fences are not headings and are ignored.
   If the config sets `merge_sections`, consecutive short sections in the
   same file are joined while they fit in `chunk_size`.
2. Each section is packed line by line into chunks of at most `chunk_size`
   tokens (config tokenizer, cl100k_base). Each new chunk starts with up to
   `overlap` tokens of trailing lines from the previous chunk. Cuts happen
   only between lines, so sentences and code lines are never split. A
   single line longer than `chunk_size` is the one exception: it is split by
   tokens.

Writes one JSON object per chunk to data/processed/chunks.jsonl:
    chunk_id, file, heading, text, n_tokens
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

import tiktoken

from config import ROOT, load_config

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


def split_sections(text: str) -> list[tuple[str, list[str]]]:
    """Return [(heading_path, lines)]; a section's lines start with its heading line."""
    sections: list[tuple[str, list[str]]] = []
    stack: list[tuple[int, str]] = []  # (level, title)
    current: list[str] = []
    path = ""
    in_fence = False

    def has_body(lines: list[str]) -> bool:
        # True if the section has content beyond its heading line and `---` rules.
        return any(l.strip() and l.strip() != "---" and not _HEADING.match(l) for l in lines)

    for line in text.split("\n"):
        if _FENCE.match(line):
            in_fence = not in_fence
        m = None if in_fence else _HEADING.match(line)
        if m:
            if has_body(current):
                sections.append((path, current))
                current = []
            # A heading with no body (e.g. "## Plugins") is carried into the next section.
            level, title = len(m.group(1)), m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            path = " > ".join(t for _, t in stack)
            current = [l for l in current if l.strip() and l.strip() != "---"] + [line]
        else:
            current.append(line)
    if has_body(current):
        sections.append((path, current))
    return sections


def pack_lines(lines: list[str], enc, chunk_size: int, overlap: int) -> list[str]:
    """Greedy line packing with line-aligned overlap."""
    # Pre-split any single line that alone exceeds chunk_size.
    units: list[str] = []
    for line in lines:
        toks = enc.encode(line)
        if len(toks) <= chunk_size:
            units.append(line)
        else:
            step = chunk_size - overlap
            for start in range(0, len(toks), step):
                units.append(enc.decode(toks[start:start + chunk_size]))
    sizes = [len(enc.encode(u + "\n")) for u in units]

    chunks: list[str] = []
    cur: list[int] = []      # indices into units
    n_new = 0                # units in `cur` that weren't carried over as overlap
    for i, size in enumerate(sizes):
        cur_tokens = sum(sizes[j] for j in cur)
        if cur and cur_tokens + size > chunk_size:
            if n_new:
                chunks.append("\n".join(units[j] for j in cur))
                # Carry trailing units (up to `overlap` tokens) into the next chunk.
                carry: list[int] = []
                total = 0
                for j in reversed(cur):
                    if total + sizes[j] > overlap:
                        break
                    carry.insert(0, j)
                    total += sizes[j]
                cur = carry
            # If the overlap plus this line still doesn't fit, drop the overlap.
            if sum(sizes[j] for j in cur) + size > chunk_size:
                cur = []
            n_new = 0
        cur.append(i)
        n_new += 1
    if cur and n_new:
        chunks.append("\n".join(units[j] for j in cur))
    return [c.strip("\n") for c in chunks if c.strip()]


def merge_sections(sections: list[tuple[str, list[str]]], enc, chunk_size: int) -> list[tuple[str, list[str]]]:
    """Greedily join consecutive short sections of one file while the total fits in chunk_size.

    Heading lines stay inside the text, so merged chunks still show each topic's
    heading. The merged chunk's `heading` is the path of its first section.
    Sections longer than chunk_size are left alone; pack_lines splits them later.
    """
    merged: list[tuple[str, list[str]]] = []
    cur_heading, cur_lines, cur_tokens = None, [], 0
    for heading, lines in sections:
        n = len(enc.encode("\n".join(lines)))
        if cur_lines and cur_tokens + n <= chunk_size:
            cur_lines = cur_lines + [""] + lines
            cur_tokens += n
            continue
        if cur_lines:
            merged.append((cur_heading, cur_lines))
        cur_heading, cur_lines, cur_tokens = heading, list(lines), n
    if cur_lines:
        merged.append((cur_heading, cur_lines))
    return merged


def chunk_corpus(docs_dir: Path, enc, chunk_size: int, overlap: int, merge: bool = False) -> list[dict]:
    out = []
    for path in sorted(docs_dir.rglob("*.md"), key=lambda p: p.relative_to(docs_dir).as_posix().lower()):
        rel = path.relative_to(docs_dir).as_posix()
        idx = 0
        sections = split_sections(path.read_text(encoding="utf-8"))
        if merge:
            sections = merge_sections(sections, enc, chunk_size)
        for heading, lines in sections:
            for text in pack_lines(lines, enc, chunk_size, overlap):
                out.append({
                    "chunk_id": f"{rel}#{idx:03d}",
                    "file": rel,
                    "heading": heading,
                    "text": text,
                    "n_tokens": len(enc.encode(text)),
                })
                idx += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ch = cfg["chunking"]
    docs_dir = cfg["paths"]["processed_docs"]
    if not docs_dir.is_dir():
        raise SystemExit(f"{docs_dir} not found; run src/preprocess.py first")

    enc = tiktoken.get_encoding(ch["tokenizer"])
    chunks = chunk_corpus(docs_dir, enc, ch["chunk_size"], ch["overlap"], ch.get("merge_sections", False))

    out = cfg["paths"]["chunks"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    sizes = [c["n_tokens"] for c in chunks]
    print(f"Config: {cfg['name']} (chunk_size={ch['chunk_size']}, overlap={ch['overlap']}, "
          f"merge_sections={ch.get('merge_sections', False)}, {ch['tokenizer']})")
    print(f"Wrote {len(chunks)} chunks -> {out.relative_to(ROOT)}")
    print(f"Tokens per chunk: min {min(sizes)}, median {int(statistics.median(sizes))}, "
          f"mean {statistics.mean(sizes):.0f}, max {max(sizes)}")
    over = [c["chunk_id"] for c in chunks if c["n_tokens"] > ch["chunk_size"]]
    if over:
        print(f"Chunks over chunk_size: {over}")
    print("Chunks per file: " + ", ".join(f"{f} {n}" for f, n in sorted(Counter(c['file'] for c in chunks).items())))


if __name__ == "__main__":
    main()
