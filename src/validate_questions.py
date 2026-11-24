"""Validate a question-set JSONL file against the HTTPX docs corpus.

Usage:
    python src/validate_questions.py [QUESTIONS_JSONL] [--docs DOCS_DIR]

Defaults: data/questions/pilot_v1.jsonl and data/raw/httpx/docs.

Checks
  * every non-empty line is valid JSON and is an object
  * all required fields are present with the right types and allowed values
  * ids are unique
  * every source file exists in the corpus and is not an excluded file
  * evidence is a list of {"file": ..., "quote": ...} objects; each file is
    one of the question's source_files and each quote appears verbatim in
    that file; every source file is backed by at least one quote
  * multi_doc questions cite 2+ source files

Prints counts per type, per difficulty and per source file, plus corpus files
no question cites. Exits 1 if any check fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from corpus_stats import EXCLUDED

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUESTIONS = ROOT / "data" / "questions" / "pilot_v1.jsonl"
DEFAULT_DOCS = ROOT / "data" / "raw" / "httpx" / "docs"

REQUIRED = {
    "id": str,
    "question": str,
    "reference_answer": str,
    "type": str,
    "difficulty": str,
    "source_files": list,
    "evidence": list,
}
TYPES = ("factual", "multi_doc", "reasoning", "global")
DIFFICULTIES = ("easy", "medium", "hard")
TARGET_MIX = {"factual": 15, "multi_doc": 10, "reasoning": 8, "global": 7}


def _is_evidence(x) -> bool:
    return (
        isinstance(x, dict)
        and set(x) == {"file", "quote"}
        and all(isinstance(x[k], str) and x[k].strip() for k in ("file", "quote"))
    )


def validate(path: Path, docs_dir: Path) -> tuple[list[dict], list[str]]:
    errors: list[str] = []
    questions: list[dict] = []
    seen_ids: dict[str, int] = {}
    doc_cache: dict[str, str] = {}

    def load_doc(rel: str) -> str | None:
        if rel not in doc_cache:
            p = docs_dir / rel
            doc_cache[rel] = p.read_text(encoding="utf-8") if p.is_file() else None
        return doc_cache[rel]

    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        where = f"line {lineno}"
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as e:
            errors.append(f"{where}: invalid JSON ({e})")
            continue
        if not isinstance(obj, dict):
            errors.append(f"{where}: expected a JSON object, got {type(obj).__name__}")
            continue
        if isinstance(obj.get("id"), str):
            where = f"line {lineno} ({obj['id']})"

        ok = True
        for field, ftype in REQUIRED.items():
            if field not in obj:
                errors.append(f"{where}: missing field '{field}'")
                ok = False
            elif not isinstance(obj[field], ftype):
                errors.append(f"{where}: '{field}' should be {ftype.__name__}, got {type(obj[field]).__name__}")
                ok = False
            elif ftype is str and not obj[field].strip():
                errors.append(f"{where}: '{field}' is empty")
                ok = False
            elif field == "source_files" and (not obj[field] or not all(isinstance(x, str) and x.strip() for x in obj[field])):
                errors.append(f"{where}: 'source_files' must be a non-empty list of non-empty strings")
                ok = False
            elif field == "evidence" and (not obj[field] or not all(_is_evidence(x) for x in obj[field])):
                errors.append(f"{where}: 'evidence' must be a non-empty list of {{\"file\": str, \"quote\": str}} objects")
                ok = False
        extra = set(obj) - set(REQUIRED)
        if extra:
            errors.append(f"{where}: unexpected field(s) {sorted(extra)}")
        if not ok:
            continue

        if obj["id"] in seen_ids:
            errors.append(f"{where}: duplicate id (first seen on line {seen_ids[obj['id']]})")
        seen_ids.setdefault(obj["id"], lineno)
        if obj["type"] not in TYPES:
            errors.append(f"{where}: type '{obj['type']}' not in {TYPES}")
        if obj["difficulty"] not in DIFFICULTIES:
            errors.append(f"{where}: difficulty '{obj['difficulty']}' not in {DIFFICULTIES}")
        if obj["type"] == "multi_doc" and len(set(obj["source_files"])) < 2:
            errors.append(f"{where}: multi_doc question must cite 2+ source files")

        texts: dict[str, str] = {}
        for rel in obj["source_files"]:
            if rel in EXCLUDED:
                errors.append(f"{where}: source file '{rel}' is excluded from the corpus")
            text = load_doc(rel)
            if text is None:
                errors.append(f"{where}: source file '{rel}' not found in {docs_dir}")
            else:
                texts[rel] = text

        backed = set()
        for i, ev in enumerate(obj["evidence"], 1):
            rel, quote = ev["file"], ev["quote"]
            if rel not in obj["source_files"]:
                errors.append(f"{where}: evidence #{i} file '{rel}' is not listed in source_files")
            elif rel in texts:
                if quote in texts[rel]:
                    backed.add(rel)
                else:
                    errors.append(f"{where}: evidence #{i} not found verbatim in '{rel}': {quote[:80]!r}")
        for rel in texts.keys() - backed:
            errors.append(f"{where}: source file '{rel}' has no supporting evidence quote")

        questions.append(obj)

    return questions, errors


def print_counts(title: str, counter: Counter, order=None, target=None) -> None:
    print(f"\n{title}")
    keys = list(order) if order else sorted(counter, key=lambda k: (-counter[k], k))
    width = max(len(k) for k in keys) + 2
    for k in keys:
        line = f"  {k:<{width}}{counter.get(k, 0):>4}"
        if target and k in target:
            line += f"   (target {target[k]})"
        print(line)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("questions", nargs="?", type=Path, default=DEFAULT_QUESTIONS)
    ap.add_argument("--docs", type=Path, default=DEFAULT_DOCS)
    args = ap.parse_args()

    if not args.questions.is_file():
        sys.exit(f"Questions file not found: {args.questions}")
    if not args.docs.is_dir():
        sys.exit(f"Docs directory not found: {args.docs}")

    questions, errors = validate(args.questions, args.docs)

    print(f"File: {args.questions}")
    print(f"Questions parsed: {len(questions)}")

    if questions:
        print_counts("Per type:", Counter(q["type"] for q in questions), TYPES, TARGET_MIX)
        print_counts("Per difficulty:", Counter(q["difficulty"] for q in questions), DIFFICULTIES)
        per_file = Counter(f for q in questions for f in set(q["source_files"]))
        print_counts("Per source file (questions citing it):", per_file)

        corpus = {p.relative_to(args.docs).as_posix() for p in args.docs.rglob("*.md")} - EXCLUDED
        uncited = sorted(corpus - set(per_file))
        print(f"\nCorpus files cited: {len(corpus) - len(uncited)}/{len(corpus)}")
        if uncited:
            print("Not cited: " + ", ".join(uncited))

        mismatched = {t: n for t, n in TARGET_MIX.items() if Counter(q["type"] for q in questions)[t] != n}
        if mismatched:
            print(f"\nNote: type mix differs from target for: {', '.join(mismatched)}")

    if errors:
        print(f"\nFAILED: {len(errors)} error(s)")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)
    print("\nOK: all checks passed")


if __name__ == "__main__":
    main()
