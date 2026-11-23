"""Build the retrieval indexes: dense (embeddings + FAISS) and sparse (BM25) over the chunks of one strategy.

Output (DATA_ROOT/phase2/index/<strategy>/):
    faiss.index        IndexFlatIP over L2-normalised embeddings (inner product == cosine similarity)
    embeddings.npy     the same vectors (kept so a cosine score can be computed for any retrieved chunk)
    bm25_tokens.json   tokenised corpus; the BM25 object is rebuilt from it at load time
    index_meta.json    what was indexed and with what: embedding model, chunk-file hash, embedding hash, counts

Reproducible: nothing random is involved; the meta file lets you check that two indexes are the same.
Queries use the model's query instruction prefix; chunks do not.

Run:  python -m phase2_rag.index [--strategy structure ...] [--smoke]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Protocol

import numpy as np

from common.logging import get_logger
from common.paths import subdir
from phase2_rag.chunk import Chunk, load_chunks, load_config

log = get_logger("index")

_STOP = set("a an and are as at be by for from has have i if in is it its of on or that the their this to was were will with you your we our".split())


def bm25_tokens(text: str) -> list[str]:
    """Lowercase alphanumeric words without stopwords. Numbers are kept (return windows, fees, '30 days' matter)."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP and (len(t) > 1 or t.isdigit())]


class Embedder(Protocol):
    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray: ...


class SBertEmbedder:
    """sentence-transformers model; L2-normalised outputs; the query prefix is added to queries only."""

    def __init__(self, model_name: str, query_prefix: str = "", batch_size: int = 64, device: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.query_prefix, self.batch_size, self.name = query_prefix, batch_size, model_name

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if is_query:
            texts = [self.query_prefix + t for t in texts]
        vecs = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype="float32")


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder (no download). Smoke runs and unit tests only; never a result."""

    name = "hash-embedder"

    def __init__(self, dim: int = 128):
        self.dim = dim

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for tok in bm25_tokens(t):
                out[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def build_index(strategy: str, chunks: list[Chunk], embedder: Embedder, out_dir: Path, chunk_file: Path | None = None) -> dict:
    import faiss

    out_dir.mkdir(parents=True, exist_ok=True)
    emb = embedder.encode([c.embed_text() for c in chunks], is_query=False)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    faiss.write_index(index, str(out_dir / "faiss.index"))
    np.save(out_dir / "embeddings.npy", emb)
    (out_dir / "bm25_tokens.json").write_text(json.dumps([bm25_tokens(c.embed_text()) for c in chunks]), encoding="utf-8")
    meta = {
        "strategy": strategy, "embedding_model": getattr(embedder, "name", type(embedder).__name__), "n_chunks": len(chunks),
        "dim": int(emb.shape[1]), "chunk_file_sha256_16": _sha(chunk_file) if chunk_file else None,
        "embeddings_sha256_16": hashlib.sha256(emb.tobytes()).hexdigest()[:16],
    }
    (out_dir / "index_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", nargs="*", help="default: all strategies in configs/phase2.yaml")
    ap.add_argument("--smoke", action="store_true", help="hashing embedder on the smoke chunks (no model download)")
    args = ap.parse_args()
    cfg = load_config()
    ecfg = cfg["embedding"]
    embedder = HashEmbedder() if args.smoke else SBertEmbedder(ecfg["model"], ecfg["query_prefix"], ecfg["batch_size"])
    for name in args.strategy or list(cfg["chunking"]):
        chunk_file = subdir("phase2", "smoke_chunks" if args.smoke else "chunks") / f"{name}.jsonl"
        chunks = load_chunks(chunk_file)
        out = subdir("phase2", "smoke_index" if args.smoke else "index", name)
        meta = build_index(name, chunks, embedder, out, chunk_file)
        log.info("indexed %-10s %5d chunks, dim %d -> %s", name, meta["n_chunks"], meta["dim"], out)


if __name__ == "__main__":
    main()
