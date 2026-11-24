"""Evaluate the retriever against the question set's evidence quotes.

Usage:
    python src/eval_retrieval.py [--config experiments/retrieval_v1.json]

Relevance: a chunk is relevant to a question if it is from an evidence item's
file and contains that item's quote (after the same markup cleaning that
preprocess.py applies to the docs).

Per question, with K = max(k_values) chunks retrieved:
  Recall@k  fraction of the question's (matchable) evidence quotes found in
            at least one of the top-k chunks
  Hit@k     1 if any relevant chunk is in the top k, else 0
  RR        1 / rank of the first relevant chunk within the top K (0 if none);
            MRR is the mean over questions

Evidence quotes that match no chunk are reported and excluded from that
question's Recall denominator. Questions with no matchable quotes are
excluded from the metrics.

Writes one JSON record per question to results/retrieval_eval.jsonl.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from statistics import mean

from config import ROOT, load_config
from preprocess import strip_markup
from retriever import get_retriever

TYPES = ("factual", "multi_doc", "reasoning", "global")


def evaluate(cfg: dict) -> tuple[list[dict], list[tuple[str, str, str]]]:
    k_values = sorted(cfg["k_values"])
    K = max(k_values)
    retriever = get_retriever(cfg["_config_path"])
    chunks = retriever.chunks

    questions = [json.loads(l) for l in cfg["paths"]["questions"].read_text(encoding="utf-8").splitlines() if l.strip()]
    records, unmatched = [], []

    for q in questions:
        # Map each evidence quote to the chunks that contain it.
        quote_chunks: list[set[str]] = []
        for ev in q["evidence"]:
            quote = strip_markup(ev["quote"]).strip()
            hits = {c["chunk_id"] for c in chunks if c["file"] == ev["file"] and quote in c["text"]}
            if hits:
                quote_chunks.append(hits)
            else:
                unmatched.append((q["id"], ev["file"], ev["quote"]))
        relevant = set().union(*quote_chunks) if quote_chunks else set()

        retrieved = retriever.retrieve(q["question"], K)
        ranked_ids = [cid for cid, _ in retrieved]
        first = next((i + 1 for i, cid in enumerate(ranked_ids) if cid in relevant), None)

        metrics = {}
        if quote_chunks:
            for k in k_values:
                top = set(ranked_ids[:k])
                metrics[f"recall@{k}"] = sum(1 for s in quote_chunks if s & top) / len(quote_chunks)
                metrics[f"hit@{k}"] = int(bool(relevant & top))
            metrics["rr"] = 1 / first if first else 0.0

        records.append({
            "config": cfg["name"],
            "id": q["id"],
            "type": q["type"],
            "difficulty": q["difficulty"],
            "question": q["question"],
            "retrieved": [{"chunk_id": cid, "score": round(s, 4), "relevant": cid in relevant} for cid, s in retrieved],
            "relevant_chunk_ids": sorted(relevant),
            "n_evidence": len(q["evidence"]),
            "n_evidence_matched": len(quote_chunks),
            "first_relevant_rank": first,
            "metrics": metrics,
        })
    return records, unmatched


def summarize(records: list[dict], k_values: list[int]) -> None:
    scored = [r for r in records if r["metrics"]]
    groups = {"overall": scored}
    for t in TYPES:
        groups[t] = [r for r in scored if r["type"] == t]

    cols = [f"R@{k}" for k in k_values] + ["MRR"] + [f"Hit@{k}" for k in k_values]
    print(f"\n{'':<11}{'n':>4}  " + "".join(f"{c:>7}" for c in cols))
    for name, rs in groups.items():
        if not rs:
            continue
        vals = [mean(r["metrics"][f"recall@{k}"] for r in rs) for k in k_values]
        vals.append(mean(r["metrics"]["rr"] for r in rs))
        vals += [mean(r["metrics"][f"hit@{k}"] for r in rs) for k in k_values]
        print(f"{name:<11}{len(rs):>4}  " + "".join(f"{v:>7.3f}" for v in vals))
        if name == "overall":
            print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    k_values = sorted(cfg["k_values"])

    records, unmatched = evaluate(cfg)

    out = cfg["paths"]["results"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    emb, ch = cfg["embedding"], cfg["chunking"]
    print(f"Config: {cfg['name']}  model={emb['model']}  chunk_size={ch['chunk_size']}  overlap={ch['overlap']}  k={k_values}")
    print(f"Questions: {len(records)}  chunks: {len(get_retriever(cfg['_config_path']).chunks)}")
    summarize(records, k_values)

    K = max(k_values)
    misses = [r for r in records if r["metrics"] and not r["first_relevant_rank"]]
    if misses:
        print(f"\nNo relevant chunk in top {K} ({len(misses)}):")
        for r in misses:
            print(f"  {r['id']} [{r['type']}] {r['question'][:90]}")

    if unmatched:
        print(f"\nEvidence quotes matching NO chunk ({len(unmatched)}):")
        for qid, file, quote in unmatched:
            print(f"  {qid} {file}: {quote[:90]!r}")
    else:
        print("\nAll evidence quotes match at least one chunk.")
    print(f"\nPer-question results -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
