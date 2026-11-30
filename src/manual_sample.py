"""Export a blind sample of answers for hand-grading (the protocol's human audit).

Usage:
    python src/manual_sample.py full_v1 [--n 40] [--seed 42] [--force]

Writes
  results/manual_review.csv      sample_id, question, reference_answer, answer, my_label (empty)
  results/manual_review_key.csv  sample_id -> question_id, strategy. Don't open it until you've graded.

The sample is stratified by strategy (40 over 6 strategies: 7,7,7,7,6,6, with the
strategies that get the extra row chosen at random) and then shuffled, so the
row order reveals nothing. Judge labels and strategies are not in the review file.
Fill my_label with correct / partial / incorrect / abstained (or c / p / i / a).
An existing manual_review.csv is never overwritten without --force, so your labels are safe.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys

from config import ROOT
from judge import latest_rows
from run_experiment import load_questions, load_run_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_name")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="overwrite an existing manual_review.csv")
    args = ap.parse_args()

    out = ROOT / "results" / "manual_review.csv"
    key_out = ROOT / "results" / "manual_review_key.csv"
    if out.exists() and not args.force:
        sys.exit(f"{out.relative_to(ROOT)} already exists (it may hold your labels). Use --force to overwrite.")

    cfg = load_run_config(args.run_name)
    questions = {q["id"]: q for q in load_questions(cfg)}
    rows = [r for r in latest_rows(ROOT / "results" / f"{args.run_name}.jsonl").values() if not r.get("error")]
    strategies = [s for s in cfg["strategies"] if any(r["strategy"] == s for r in rows)]

    rng = random.Random(args.seed)
    base, extra = divmod(args.n, len(strategies))
    gets_extra = set(rng.sample(strategies, extra))
    sample = []
    for s in strategies:
        pool = sorted((r for r in rows if r["strategy"] == s), key=lambda r: r["question_id"])
        sample += rng.sample(pool, base + (s in gets_extra))
    rng.shuffle(sample)

    with out.open("w", newline="", encoding="utf-8") as f, key_out.open("w", newline="", encoding="utf-8") as fk:
        w, wk = csv.writer(f), csv.writer(fk)
        w.writerow(["sample_id", "question", "reference_answer", "answer", "my_label"])
        wk.writerow(["sample_id", "question_id", "strategy", "model"])
        for i, r in enumerate(sample, 1):
            sid = f"s{i:02d}"
            q = questions[r["question_id"]]
            w.writerow([sid, q["question"], q["reference_answer"], (r["answer"] or "").strip(), ""])
            wk.writerow([sid, r["question_id"], r["strategy"], r["model"]])

    counts = {s: sum(r["strategy"] == s for r in sample) for s in strategies}
    print(f"Wrote {len(sample)} rows -> {out.relative_to(ROOT)} (key: {key_out.relative_to(ROOT)})")
    print(f"Per strategy: {counts}; distinct questions: {len({r['question_id'] for r in sample})}")


if __name__ == "__main__":
    main()
