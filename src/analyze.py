"""Analyse a judged run: human-vs-judge agreement, accuracy vs cost, contamination.

Usage:
    python src/analyze.py full_v1

Inputs
  results/<run>.jsonl           answers (tokens, latency)
  results/<run>_judged.jsonl    judge labels (src/judge.py)
  results/manual_review.csv     your labels (src/manual_sample.py), optional
  results/manual_review_key.csv sample_id -> question_id, strategy

Prints
  1. Your agreement with the judge on the hand-graded sample (exact agreement,
     Cohen's kappa, confusion matrix). Protocol: below 75% the judge is unreliable.
  2. Accuracy (correct 1, partial 0.5, otherwise 0) by strategy, with label counts,
     avg input tokens, avg compute latency and avg wall-clock latency.
  3. The same by strategy x question type.
  4. Questions closed_book got correct (possible training-data contamination).
Saves results/accuracy_vs_tokens.png: one point per strategy, x = avg input
tokens (log scale), y = accuracy.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from statistics import mean

from config import ROOT
from judge import LABELS, latest_rows
from run_experiment import load_questions, load_run_config

TYPES = ("factual", "multi_doc", "reasoning", "global")
SHORT = {"c": "correct", "p": "partial", "i": "incorrect", "a": "abstained", "idk": "abstained"}


def table(headers, rows, align_left=1):
    cells = [[str(h) for h in headers]] + [[str(c) for c in r] for r in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    for j, r in enumerate(cells):
        print("  " + "  ".join(c.ljust(w) if i < align_left else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths))))
        if j == 0:
            print("  " + "  ".join("-" * w for w in widths))


def avg(xs):
    xs = [x for x in xs if x is not None]
    return mean(xs) if xs else None


GRADERS = (("my_label", "human (you)"),
           ("claude_label", "AI second grader (Claude, blind; NOT a human audit)"))


def agreement(judged: dict) -> None:
    print("\n1. Audit labels vs the judge (results/manual_review.csv)")
    review, key = ROOT / "results" / "manual_review.csv", ROOT / "results" / "manual_review_key.csv"
    if not review.is_file() or not key.is_file():
        print("  (no manual review yet: run src/manual_sample.py, then fill my_label)")
        return
    for column, who in GRADERS:
        print(f"\n  [{column}] {who}")
        agreement_for(judged, review, key, column)


def agreement_for(judged: dict, review, key, column: str) -> None:
    keys = {r["sample_id"]: r for r in csv.DictReader(key.open(encoding="utf-8"))}
    pairs, bad = [], []
    for r in csv.DictReader(review.open(encoding="utf-8")):
        mine = (r.get(column) or "").strip().lower()
        if not mine:
            continue
        mine = SHORT.get(mine, mine)
        if mine not in LABELS:
            bad.append(f"{r['sample_id']}={r['my_label']!r}")
            continue
        k = keys[r["sample_id"]]
        j = judged.get((k["question_id"], k["strategy"], k["model"]))
        if j and j.get("label"):
            pairs.append((mine, j["label"]))
    if bad:
        print(f"  ignored unknown labels: {', '.join(bad)}")
    if not pairs:
        print(f"  ({column} is empty, or the sampled rows aren't judged yet)")
        return
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[l] * cb[l] for l in LABELS) / n**2
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    score = {"correct": 1, "partial": 0.5}
    po_score = sum(abs(score.get(a, 0) - score.get(b, 0)) < 0.01 for a, b in pairs) / n
    verdict = "OK (>= 75%)" if po >= 0.75 else "BELOW 75%: judge unreliable per protocol"
    print(f"  graded: {n}   exact agreement: {po:.0%}  [{verdict}]   Cohen's kappa: {kappa:.2f}   "
          f"same score: {po_score:.0%}")
    print("  confusion (rows = audit label, columns = judge):")
    table(["audit \\ judge", *LABELS], [[a, *[sum(1 for x, y in pairs if x == a and y == b) for b in LABELS]]
                                       for a in LABELS])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_name")
    args = ap.parse_args()

    cfg = load_run_config(args.run_name)
    questions = {q["id"]: q for q in load_questions(cfg)}
    answers = latest_rows(ROOT / "results" / f"{args.run_name}.jsonl")
    judged = {k: r for k, r in latest_rows(ROOT / "results" / f"{args.run_name}_judged.jsonl").items()
              if not r.get("error")}
    rows = [dict(a, label=judged[k]["label"], score=judged[k]["score"]) for k, a in answers.items() if k in judged]
    print(f"Run {args.run_name}: {len(answers)} answers, {len(rows)} judged")
    if not rows:
        return

    agreement(judged)

    strategies = [s for s in cfg["strategies"] if any(r["strategy"] == s for r in rows)]
    stats = {}
    print("\n2. Accuracy by strategy (correct 1, partial 0.5)")
    out = []
    for s in strategies:
        rs = [r for r in rows if r["strategy"] == s]
        c = Counter(r["label"] for r in rs)
        stats[s] = (avg(r["prompt_eval_count"] for r in rs), mean(r["score"] for r in rs))
        out.append([s, len(rs), f"{stats[s][1]:.3f}", *[c[l] for l in LABELS], f"{stats[s][0]:,.0f}",
                    f"{avg(r['compute_latency_s'] for r in rs):.1f}", f"{avg(r['latency_s'] for r in rs):.1f}"])
    table(["strategy", "n", "accuracy", *LABELS, "avg in tok", "avg compute s", "avg wall s"], out)

    print("\n3. Accuracy by strategy x question type")
    out = []
    for s in strategies:
        first = True
        for t in TYPES:
            rs = [r for r in rows if r["strategy"] == s and r["type"] == t]
            if rs:
                out.append([s if first else "", t, len(rs), f"{mean(r['score'] for r in rs):.3f}",
                            f"{avg(r['prompt_eval_count'] for r in rs):,.0f}",
                            f"{avg(r['compute_latency_s'] for r in rs):.1f}"])
                first = False
    table(["strategy", "type", "n", "accuracy", "avg in tok", "avg compute s"], out, align_left=2)
    print("  accuracy matrix:")
    table(["strategy", *TYPES], [[s, *[f"{mean(r['score'] for r in rows if r['strategy'] == s and r['type'] == t):.2f}"
                                       if any(r['strategy'] == s and r['type'] == t for r in rows) else "-"
                                       for t in TYPES]] for s in strategies])

    print("\n4. closed_book answers judged correct (possible contamination)")
    cb = sorted((r for r in rows if r["strategy"] == "closed_book" and r["label"] == "correct"),
                key=lambda r: r["question_id"])
    for r in cb:
        print(f"  {r['question_id']} [{r['type']}] {questions[r['question_id']]['question'][:100]}")
    partial = sorted(r["question_id"] for r in rows if r["strategy"] == "closed_book" and r["label"] == "partial")
    print(f"  {len(cb)} correct" + (f"; partial: {', '.join(partial)}" if partial else ""))

    plot(stats, ROOT / "results" / "accuracy_vs_tokens.png", args.run_name, len(questions))


def plot(stats: dict, path, run: str, n_q: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, mark = "#1f2328", "#59636e", "#e6e8eb", "#2a6fdb"
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    xs = [v[0] for v in stats.values()]
    ys = [v[1] for v in stats.values()]
    ax.scatter(xs, ys, s=64, color=mark, edgecolor="white", linewidth=2, zorder=3)
    for s, (x, y) in stats.items():
        ax.annotate(s, (x, y), xytext=(8, 4), textcoords="offset points", fontsize=9, color=ink)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(min(xs) / 1.6, max(xs) * 2.2)
    ax.set_xlabel("Average input tokens per question (log scale)", color=muted)
    ax.set_ylabel("Accuracy (correct = 1, partial = 0.5)", color=muted)
    ax.set_title(f"Accuracy vs input tokens, {run} ({n_q} questions)", color=ink, loc="left", fontsize=11)
    ax.grid(True, which="major", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(grid)
    ax.tick_params(colors=muted, labelsize=9)
    fig.tight_layout()
    fig.savefig(path)
    print(f"\nPlot -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
