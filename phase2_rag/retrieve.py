"""Retrieval over a built index: dense, BM25 or hybrid.

    dense    cosine similarity between the query embedding and the chunk embeddings (FAISS inner product)
    bm25     Okapi BM25 over the tokenised chunks
    hybrid   Reciprocal Rank Fusion of the two rankings:  score(d) = sum over rankers of 1 / (rrf_k + rank(d))
             RRF uses ranks only, so the incomparable score scales of cosine and BM25 do not matter.

Every hit also carries its dense cosine similarity to the query, whatever the mode. The guardrail threshold tau
is applied to `max_dense_sim`: the best cosine similarity between the query and ANY chunk, a property of the query
and the corpus that does not depend on the retrieval mode.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common.paths import subdir
from phase2_rag.chunk import Chunk, load_chunks, load_config
from phase2_rag.index import Embedder, SBertEmbedder, bm25_tokens

MODES = ("dense", "bm25", "hybrid")


@dataclass
class Hit:
    chunk: Chunk
    rank: int  # 1 = best
    score: float  # score of the mode that produced the ranking (cosine, BM25 or RRF)
    dense_sim: float  # cosine similarity to the query, always available


@dataclass
class Retrieval:
    query: str
    mode: str
    hits: list[Hit]
    max_dense_sim: float  # best cosine similarity over the whole corpus (used for the tau fallback)


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion. `rankings` are lists of item ids, best first. Returns (id, score) best first."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            score[item] = score.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))


class Retriever:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray, bm25_corpus: list[list[str]], embedder: Embedder,
                 rrf_k: int = 60, candidates: int = 50):
        from rank_bm25 import BM25Okapi

        self.chunks, self.emb, self.embedder = chunks, embeddings, embedder
        self.bm25 = BM25Okapi(bm25_corpus)
        self.rrf_k, self.candidates = rrf_k, candidates

    @classmethod
    def load(cls, strategy: str, embedder: Embedder | None = None, root: Path | None = None, smoke: bool = False) -> "Retriever":
        cfg = load_config()
        base = Path(root) if root else subdir("phase2")
        chunks = load_chunks(base / ("smoke_chunks" if smoke else "chunks") / f"{strategy}.jsonl")
        idx = base / ("smoke_index" if smoke else "index") / strategy
        emb = np.load(idx / "embeddings.npy")
        corpus = json.loads((idx / "bm25_tokens.json").read_text(encoding="utf-8"))
        if embedder is None:
            e = cfg["embedding"]
            embedder = SBertEmbedder(e["model"], e["query_prefix"], e["batch_size"])
        return cls(chunks, emb, corpus, embedder, cfg["retrieval"]["rrf_k"], cfg["retrieval"]["candidates"])

    def _dense_ranking(self, qvec: np.ndarray, n: int) -> list[int]:
        sims = self.emb @ qvec
        top = np.argpartition(-sims, min(n, len(sims) - 1))[:n]
        return [int(i) for i in top[np.argsort(-sims[top], kind="stable")]]

    def _bm25_ranking(self, query: str, n: int) -> list[int]:
        scores = self.bm25.get_scores(bm25_tokens(query))
        top = np.argpartition(-scores, min(n, len(scores) - 1))[:n]
        return [int(i) for i in top[np.argsort(-scores[top], kind="stable")] if scores[i] > 0]

    def search(self, query: str, k: int = 4, mode: str = "hybrid") -> Retrieval:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        qvec = self.embedder.encode([query], is_query=True)[0]
        sims = self.emb @ qvec
        n = max(self.candidates, k)
        if mode == "dense":
            ranked = [(i, float(sims[i])) for i in self._dense_ranking(qvec, k)]
        elif mode == "bm25":
            order = self._bm25_ranking(query, k)
            scores = self.bm25.get_scores(bm25_tokens(query))
            ranked = [(i, float(scores[i])) for i in order]
        else:
            fused = rrf([self._dense_ranking(qvec, n), self._bm25_ranking(query, n)], self.rrf_k)
            ranked = fused[:k]
        hits = [Hit(self.chunks[i], r, s, float(sims[i])) for r, (i, s) in enumerate(ranked, start=1)]
        return Retrieval(query, mode, hits, float(sims.max()))
