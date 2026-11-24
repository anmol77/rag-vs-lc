"""Dense retriever: bge-small-en-v1.5 embeddings + exact cosine search in numpy.

Usage (CLI smoke test):
    python src/retriever.py "How do I disable SSL verification?" [-k 5] [--config ...]

Library:
    from retriever import retrieve
    retrieve("question", k=5)  # -> [(chunk_id, score), ...], best first

* Chunks are embedded once, optionally prefixed with "file | heading" for
  context, and L2-normalized, so cosine similarity is a dot product.
* Questions get BGE's query instruction prefix; chunks don't.
* Chunk embeddings are cached in an .npz keyed on a hash of the chunks and
  the embedding settings; the cache rebuilds automatically when either changes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import lru_cache

import numpy as np

from config import load_config


def _chunk_text_for_embedding(chunk: dict, with_header: bool) -> str:
    if not with_header:
        return chunk["text"]
    header = chunk["file"] + (f" | {chunk['heading']}" if chunk["heading"] else "")
    return f"{header}\n{chunk['text']}"


class Retriever:
    def __init__(self, config_path: str | None = None):
        from sentence_transformers import SentenceTransformer  # slow import; keep it local

        self.cfg = load_config(config_path)
        emb = self.cfg["embedding"]
        self.query_instruction = emb["query_instruction"]
        self.normalize = emb["normalize"]
        self.batch_size = emb["batch_size"]

        chunks_path = self.cfg["paths"]["chunks"]
        if not chunks_path.is_file():
            raise FileNotFoundError(f"{chunks_path} not found; run src/chunk.py first")
        self.chunks = [json.loads(l) for l in chunks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.chunk_ids = [c["chunk_id"] for c in self.chunks]
        self.by_id = {c["chunk_id"]: c for c in self.chunks}

        self.model = SentenceTransformer(emb["model"])
        texts = [_chunk_text_for_embedding(c, emb["embed_with_header"]) for c in self.chunks]
        self.matrix = self._load_or_build(texts)

    def _load_or_build(self, texts: list[str]) -> np.ndarray:
        emb = self.cfg["embedding"]
        key = hashlib.sha256(json.dumps(
            {"texts": texts, "model": emb["model"], "normalize": emb["normalize"]}
        ).encode()).hexdigest()
        cache = self.cfg["paths"]["embeddings_cache"]
        if cache.is_file():
            data = np.load(cache, allow_pickle=False)
            if str(data["key"]) == key:
                return data["matrix"]
        matrix = self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=self.normalize,
            convert_to_numpy=True, show_progress_bar=False,
        ).astype(np.float32)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, key=np.array(key), matrix=matrix)
        return matrix

    def retrieve(self, question: str, k: int) -> list[tuple[str, float]]:
        q = self.model.encode(
            [self.query_instruction + question], normalize_embeddings=self.normalize,
            convert_to_numpy=True, show_progress_bar=False,
        )[0].astype(np.float32)
        scores = self.matrix @ q  # cosine similarity (vectors are unit length)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(self.chunk_ids[i], float(scores[i])) for i in top]


@lru_cache(maxsize=4)
def get_retriever(config_path: str | None = None) -> Retriever:
    return Retriever(config_path)


def retrieve(question: str, k: int, config_path: str | None = None) -> list[tuple[str, float]]:
    """Top-k chunks for a question as [(chunk_id, score)], highest score first."""
    return get_retriever(config_path).retrieve(question, k)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    r = get_retriever(args.config)
    for cid, score in r.retrieve(args.question, args.k):
        c = r.by_id[cid]
        print(f"{score:.3f}  {cid:<34} {c['heading']}")


if __name__ == "__main__":
    main()
