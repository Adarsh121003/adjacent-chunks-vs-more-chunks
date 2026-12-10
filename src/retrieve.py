"""BM25, dense (nomic-embed-text) and hybrid RRF rankings over the whole corpus."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I does not add the script dir

import numpy as np
import requests
from rank_bm25 import BM25Okapi
from tqdm import tqdm

from common import DATA, EMBED_MODEL, EVAL, OLLAMA_URL, read_jsonl, word_tokens

DEPTH = 100
RRF_K = 60
BATCH = 16
# nomic-embed-text expects task prefixes.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


class BM25Index:
    def __init__(self, chunks: list[dict]):
        self.ids = [c["chunk_id"] for c in chunks]
        self.bm25 = BM25Okapi([word_tokens(c["text"]) for c in chunks])

    def search(self, query: str, k: int = DEPTH) -> list[str]:
        scores = self.bm25.get_scores(word_tokens(query))
        order = np.argsort(-scores, kind="stable")[:k]
        return [self.ids[i] for i in order]


def embed(texts: list[str]) -> np.ndarray:
    r = requests.post(f"{OLLAMA_URL}/api/embed", json={"model": EMBED_MODEL, "input": texts}, timeout=600)
    r.raise_for_status()
    v = np.asarray(r.json()["embeddings"], dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class DenseIndex:
    def __init__(self, chunks: list[dict], cache: Path):
        self.ids = [c["chunk_id"] for c in chunks]
        key = hashlib.sha256("\n".join(c["chunk_id"] + c["text"] for c in chunks).encode()).hexdigest()[:16]
        meta = cache.with_suffix(".json")
        if cache.exists() and meta.exists() and json.loads(meta.read_text())["key"] == key:
            self.emb = np.load(cache)
        else:
            t0 = time.time()
            parts = [
                embed([DOC_PREFIX + c["text"] for c in chunks[i : i + BATCH]])
                for i in tqdm(range(0, len(chunks), BATCH), desc=f"embed {cache.stem}")
            ]
            self.emb = np.vstack(parts)
            np.save(cache, self.emb)
            meta.write_text(json.dumps({"key": key, "seconds": round(time.time() - t0, 1)}))

    def search_many(self, queries: list[str], k: int = DEPTH) -> list[list[str]]:
        q = np.vstack([embed([QUERY_PREFIX + t for t in queries[i : i + BATCH]])
                       for i in range(0, len(queries), BATCH)])
        sims = q @ self.emb.T
        order = np.argsort(-sims, axis=1, kind="stable")[:, :k]
        return [[self.ids[j] for j in row] for row in order]


def rrf(rank_lists: list[list[str]], k: int = RRF_K, depth: int = DEPTH) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rank_lists:
        for r, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + r + 1)
    return sorted(scores, key=lambda c: (-scores[c], c))[:depth]


def main() -> None:
    seen, questions = set(), []
    for name in ("questions.jsonl", "boundary_questions.jsonl"):
        for q in read_jsonl(EVAL / name):
            if q["id"] not in seen:
                seen.add(q["id"])
                questions.append(q)
    texts = [q["question"] for q in questions]
    out: dict = {}
    for corpus in ("100", "300"):
        chunks = read_jsonl(DATA / f"chunks_{corpus}.jsonl")
        bm = BM25Index(chunks)
        dense = DenseIndex(chunks, DATA / f"emb_{corpus}.npy")
        bm_r = [bm.search(t) for t in texts]
        de_r = dense.search_many(texts)
        out[corpus] = {
            "bm25": {q["id"]: r for q, r in zip(questions, bm_r)},
            "dense": {q["id"]: r for q, r in zip(questions, de_r)},
            "hybrid": {q["id"]: rrf([a, b]) for q, a, b in zip(questions, bm_r, de_r)},
        }
        print(f"corpus {corpus}: ranked {len(questions)} questions")
    (DATA / "rankings.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
