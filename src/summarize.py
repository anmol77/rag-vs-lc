"""Print a one-screen summary of the project's results so far.

Usage:
    python src/summarize.py [--run smoke]

Sections
  1. Step 5 long-context feasibility (results/feasibility.jsonl)
  2. Step 6 retrieval: Recall@1/3/5 and MRR, overall and by question type,
     for every results/retrieval_eval*.jsonl
  3. Unmatched evidence quotes per retrieval config
  4. Answer run (results/<run>.jsonl): per strategy, rows, avg input/output
     tokens, avg latency (wall clock, compute without model load, load,
     retrieval), errors and warning flags.
     Uses the latest row per (question, strategy, model), so retried errors
     don't double count.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from config import ROOT

RESULTS = ROOT / "results"
TYPES = ("factual", "multi_doc", "reasoning", "global")
STRATEGY_ORDER = ("closed_book", "long_context")


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def avg(values) -> float | None:
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def fmt(v, digits: int = 0) -> str:
    if v is None:
        return "-"
    return f"{v:,.{digits}f}" if isinstance(v, (int, float)) else str(v)


def table(headers: list[str], rows: list[list], align_left: int = 1) -> None:
    cells = [[str(h) for h in headers]] + [[str(c) for c in r] for r in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    for j, r in enumerate(cells):
        print("  " + "  ".join(c.ljust(w) if i < align_left else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths))))
        if j == 0:
            print("  " + "  ".join("-" * w for w in widths))


def section_feasibility() -> None:
    print("\n1. Step 5: long-context feasibility (full corpus + q01, num_ctx=32768)")
    rows = read_jsonl(RESULTS / "feasibility.jsonl")
    if not rows:
        print("  (no results/feasibility.jsonl)")
        return
    table(
        ["model", "input tok", "output tok", "latency s", "load s", "prompt s", "gen s", "truncation", "thinking"],
        [[r["model"], fmt(r.get("prompt_eval_count")), fmt(r.get("eval_count")), fmt(r.get("latency_s"), 1),
          fmt(r.get("load_s"), 1), fmt(r.get("prompt_eval_s"), 1), fmt(r.get("eval_s"), 1),
          "yes" if r.get("truncation_risk") else "no",
          "leaked" if (r.get("thinking_present") or r.get("thinking_leaked")) else "off"] for r in rows],
    )


def section_retrieval() -> None:
    files = sorted(RESULTS.glob("retrieval_eval*.jsonl"))
    by_config: dict[str, list[dict]] = {}
    for f in files:
        for r in read_jsonl(f):
            by_config.setdefault(r["config"], []).append(r)

    print("\n2. Step 6: retrieval (evidence-quote recall)")
    if not by_config:
        print("  (no results/retrieval_eval*.jsonl)")
        return
    rows = []
    for name in sorted(by_config):
        scored = [r for r in by_config[name] if r["metrics"]]
        for group in ("overall",) + TYPES:
            rs = scored if group == "overall" else [r for r in scored if r["type"] == group]
            if not rs:
                continue
            rows.append([name if group == "overall" else "", group, len(rs)]
                        + [fmt(avg(r["metrics"][f"recall@{k}"] for r in rs), 3) for k in (1, 3, 5)]
                        + [fmt(avg(r["metrics"]["rr"] for r in rs), 3)])
    table(["config", "type", "n", "R@1", "R@3", "R@5", "MRR"], rows, align_left=2)

    print("\n3. Unmatched evidence quotes (quotes found in no chunk)")
    table(["config", "unmatched", "of quotes"],
          [[name, sum(r["n_evidence"] - r["n_evidence_matched"] for r in rs), sum(r["n_evidence"] for r in rs)]
           for name, rs in sorted(by_config.items())])


def section_run(run: str) -> None:
    rows = read_jsonl(RESULTS / f"{run}.jsonl")
    print(f"\n4. Answer run '{run}' (results/{run}.jsonl)")
    if not rows:
        print("  (no rows yet)")
        return
    latest: dict[tuple, dict] = {}
    for r in rows:
        latest[(r["question_id"], r["strategy"], r["model"])] = r

    by_strategy: dict[str, list[dict]] = defaultdict(list)
    for r in latest.values():
        by_strategy[r["strategy"]].append(r)
    def strategy_key(s: str):
        if s in STRATEGY_ORDER:
            return (STRATEGY_ORDER.index(s), 0, s)
        m = re.match(r"rag_k(\d+)$", s)
        return (len(STRATEGY_ORDER), int(m.group(1)) if m else 0, s)

    order = sorted(by_strategy, key=strategy_key)

    out = []
    for s in order:
        rs = by_strategy[s]
        ok = [r for r in rs if not r.get("error")]
        flags = []
        for key, label in (("truncation_risk", "trunc"), ("thinking_leaked", "think")):
            n = sum(1 for r in ok if r.get(key))
            if n:
                flags.append(f"{label}:{n}")
        n_cache = sum(1 for r in ok if r.get("cache_hit") or r.get("possible_cache_hit"))  # old rows: possible_cache_hit
        if n_cache:
            flags.append(f"cache:{n_cache}")
        n_mismatch = sum(1 for r in ok if r.get("token_count_match") is False)
        if n_mismatch:
            flags.append(f"tok-mismatch:{n_mismatch}")
        n_len = sum(1 for r in ok if r.get("done_reason") == "length")
        if n_len:
            flags.append(f"cut-off:{n_len}")
        out.append([
            s, len(rs),
            fmt(avg(r.get("prompt_eval_count") for r in ok)),
            fmt(avg(r.get("eval_count") for r in ok)),
            fmt(avg(r.get("latency_s") for r in ok), 1),
            fmt(avg(r.get("compute_latency_s") for r in ok), 1),
            fmt(avg(r.get("load_s") for r in ok), 1),
            fmt(avg(r.get("retrieval_latency_s") for r in ok), 3),
            sum(1 for r in rs if r.get("error")),
            ", ".join(flags) or "-",
        ])
    models = sorted({r["model"] for r in latest.values()})
    print(f"  model: {', '.join(models)}; questions: {len({r['question_id'] for r in latest.values()})}")
    table(["strategy", "rows", "avg in tok", "avg out tok", "avg latency s", "avg compute s", "avg load s",
           "avg retr s", "errors", "flags"], out)
    print("  latency = wall clock per row; compute = retrieval + prompt eval + generation (no model load)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="smoke")
    args = ap.parse_args()
    print("=" * 78)
    print("rag-vs-lc summary")
    print("=" * 78)
    section_feasibility()
    section_retrieval()
    section_run(args.run)
    print()


if __name__ == "__main__":
    main()
