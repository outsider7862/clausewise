"""Chunking strategies for the RAG index.

Three strategies are compared in the ablation (configs/phase2.yaml):
    fixed_256   token windows of 256 with overlap 32, ignoring structure
    fixed_512   token windows of 512 with overlap 64, ignoring structure
    structure   one chunk per section; a token window with overlap only inside long sections;
                very short sections are merged into a neighbour (expected to be best)

IDs
    chunk_id    "<doc_id>_Chunk<k>", k = 1, 2, ... per document and strategy (shown in answers as [daraz-returns_Chunk4])
    section_id  the section the chunk mostly comes from. Benchmark gold labels are at section level, so changing the
                chunking never invalidates them; retrieval metrics map chunks to sections.
    section_ids every section the chunk overlaps (a fixed window can straddle a boundary; merged short sections too)

Every chunk keeps: doc_id, company, policy_type, section_id(s), section_path, page, char span, token count.
All strategies use the same "document stream" (a document's sections joined by a blank line), so a chunk's
char_start/char_end index the same text in every strategy and chunk text == stream[char_start:char_end].

Tokens are word pieces of the embedding model, so "256 tokens" means what the encoder actually sees.

Run:  python -m phase2_rag.chunk [--strategy structure] [--smoke]
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import yaml

from common.logging import get_logger
from common.paths import REPO_ROOT, subdir

log = get_logger("chunk")
SEP = "\n\n"


class TokenOffsets(Protocol):
    def __call__(self, text: str) -> list[tuple[int, int]]: ...


def word_offsets(text: str) -> list[tuple[int, int]]:
    """Whitespace-word 'tokens'. Used by tests and the CPU smoke run; real runs use the embedding tokenizer."""
    return [m.span() for m in re.finditer(r"\S+", text)]


def hf_offsets(model_name: str) -> TokenOffsets:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)

    def offsets(text: str) -> list[tuple[int, int]]:
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False, verbose=False)
        return [tuple(o) for o in enc["offset_mapping"]]

    return offsets


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    company: str
    policy_type: str
    section_id: str  # primary section (largest share of the chunk)
    section_ids: list[str]  # every section the chunk overlaps
    section_path: str
    page: int
    char_start: int  # in the document stream
    char_end: int
    n_tokens: int
    text: str

    def embed_text(self) -> str:
        """What gets embedded and BM25-indexed: a short metadata header (company, type, section path) plus the text."""
        return f"{self.company} | {self.policy_type} | {self.section_path}\n{self.text}"


def build_stream(sections: list[dict]) -> tuple[str, list[tuple[int, int]]]:
    """A document's sections joined by a blank line, and each section's (start, end) char span in that stream."""
    parts, spans, pos = [], [], 0
    for s in sections:
        spans.append((pos, pos + len(s["text"])))
        parts.append(s["text"])
        pos += len(s["text"]) + len(SEP)
    return SEP.join(parts), spans


def _windows(n_tokens: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Token index windows [i, j) of `size` with `overlap`; the last window always ends at n_tokens."""
    if n_tokens <= size:
        return [(0, n_tokens)]
    stride = size - overlap
    out, i = [], 0
    while True:
        j = min(i + size, n_tokens)
        out.append((i, j))
        if j == n_tokens:
            break
        i += stride
    return out


def _owner(span: tuple[int, int], sections: list[dict], sec_spans: list[tuple[int, int]]) -> tuple[str, list[str], int]:
    """(primary section_id, all overlapped section_ids, page of the primary) for a char span of the stream."""
    best, best_ov, ids = 0, -1, []
    for i, (a, b) in enumerate(sec_spans):
        ov = min(span[1], b) - max(span[0], a)
        if ov > 0:
            ids.append(sections[i]["section_id"])
            if ov > best_ov:
                best, best_ov = i, ov
    if not ids:  # a span lying only in a separator: attach to the nearest section
        best = min(range(len(sec_spans)), key=lambda i: abs(sec_spans[i][0] - span[0]))
        ids = [sections[best]["section_id"]]
    return sections[best]["section_id"], ids, best


def chunk_document(sections: list[dict], cfg: dict, offsets: TokenOffsets) -> list[Chunk]:
    if not sections:
        return []
    stream, sec_spans = build_stream(sections)
    spans: list[tuple[int, int, int]] = []  # (char_start, char_end, n_tokens)

    if cfg["kind"] == "fixed":
        offs = offsets(stream)
        for i, j in _windows(len(offs), cfg["size"], cfg["overlap"]):
            if j > i:
                spans.append((offs[i][0], offs[j - 1][1], j - i))
    elif cfg["kind"] == "structure":
        pieces: list[tuple[int, int, int]] = []  # per section or per window inside a long section
        for (a, b), s in zip(sec_spans, sections):
            offs = offsets(s["text"])
            if not offs:
                continue
            if len(offs) <= cfg["max_tokens"]:
                pieces.append((a, b, len(offs)))
            else:
                for i, j in _windows(len(offs), cfg["window"], cfg["overlap"]):
                    pieces.append((a + offs[i][0], a + offs[j - 1][1], j - i))
        # merge very short pieces into the next piece (or the previous one at the end of the document)
        merged: list[list[int]] = []
        carry: list[int] | None = None
        for p in pieces:
            cur = [p[0], p[1], p[2]]
            if carry:
                cur = [carry[0], cur[1], carry[2] + cur[2]]
                carry = None
            if cur[2] < cfg["min_tokens"]:
                carry = cur
            else:
                merged.append(cur)
        if carry:
            if merged and merged[-1][2] + carry[2] <= cfg["max_tokens"] * 2:
                merged[-1] = [merged[-1][0], carry[1], merged[-1][2] + carry[2]]
            else:
                merged.append(carry)
        spans = [tuple(m) for m in merged]
    else:
        raise ValueError(f"unknown chunking kind {cfg['kind']!r}")

    first = sections[0]
    out = []
    for k, (a, b, n) in enumerate(spans, start=1):
        sid, ids, idx = _owner((a, b), sections, sec_spans)
        out.append(Chunk(
            chunk_id=f"{first['doc_id']}_Chunk{k}", doc_id=first["doc_id"], company=first["company"],
            policy_type=first["policy_type"], section_id=sid, section_ids=ids, section_path=sections[idx]["section_path"],
            page=sections[idx]["page"], char_start=a, char_end=b, n_tokens=n, text=stream[a:b],
        ))
    return out


def load_sections(path_dir: Path) -> dict[str, list[dict]]:
    docs = {}
    for p in sorted(path_dir.glob("*.jsonl")):
        rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        if rows:
            docs[rows[0]["doc_id"]] = rows
    return docs


def load_config() -> dict:
    return yaml.safe_load((REPO_ROOT / "configs" / "phase2.yaml").read_text(encoding="utf-8"))


def chunk_corpus(strategy: str, docs: dict[str, list[dict]], offsets: TokenOffsets, cfg: dict | None = None) -> list[Chunk]:
    cfg = cfg or load_config()
    return [c for rows in docs.values() for c in chunk_document(rows, cfg["chunking"][strategy], offsets)]


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.write_text("\n".join(json.dumps(asdict(c), ensure_ascii=False) for c in chunks) + "\n", encoding="utf-8")


def load_chunks(path: Path) -> list[Chunk]:
    return [Chunk(**json.loads(x)) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", nargs="*", help="default: all strategies in configs/phase2.yaml")
    ap.add_argument("--smoke", action="store_true", help="whitespace tokens instead of downloading the tokenizer")
    args = ap.parse_args()
    cfg = load_config()
    docs = load_sections(subdir("phase2", "sections"))
    offsets = word_offsets if args.smoke else hf_offsets(cfg["embedding"]["model"])
    out_dir = subdir("phase2", "smoke_chunks" if args.smoke else "chunks")
    for name in args.strategy or list(cfg["chunking"]):
        chunks = chunk_corpus(name, docs, offsets, cfg)
        save_chunks(chunks, out_dir / f"{name}.jsonl")
        n = [c.n_tokens for c in chunks]
        log.info("%-10s %5d chunks from %d documents | tokens/chunk: min %d, median %d, max %d",
                 name, len(chunks), len(docs), min(n), sorted(n)[len(n) // 2], max(n))


if __name__ == "__main__":
    main()
