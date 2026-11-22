"""Assemble the Phase 1 clause pool -> DATA_ROOT/phase1/clauses.jsonl  (no LLM needed).

Sources (all recorded per row in the `source` field):
  policy_page   paragraphs/list items parsed from the raw policy HTML in DATA_ROOT/raw (+ raw/manual)
  unfair_tos    sentences of 50 online ToS (LexGLUE `unfair_tos`, CC BY 4.0, Lippi et al. 2019)
  ledgar        contract provisions (LexGLUE `ledgar`, CC BY 4.0, Tuggener et al. 2020), used ONLY for
                language-model volume (financial contracts: wrong domain for classification)

LexGLUE parquet files carry no document id. Rows of one ToS are contiguous in `unfair_tos`, so a
pseudo document id is assigned per block of BLOCK consecutive rows, which keeps neighbouring
sentences in the same split. This is an approximation and is stated in the README.

Run:  python -m phase1_transformers.build_pool [--ledgar-n 5000]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import re
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

from common.logging import get_logger
from common.paths import subdir
from phase1_transformers.data import save_jsonl

log = get_logger("build_pool")
HF = "https://huggingface.co/datasets/coastalcph/lex_glue/resolve/main/{cfg}/{split}-00000-of-00001.parquet"
BLOCK = 40
MIN_WORDS, MAX_WORDS = 8, 110
# unfair_tos label ids: 0 limitation of liability, 1 unilateral termination, 2 unilateral change,
# 3 content removal, 4 contract by using, 5 choice of law, 6 jurisdiction, 7 arbitration
UNFAIR_LIABILITY_ID = 0


def clean(t: str) -> str:
    return " ".join(t.replace("\xa0", " ").split())


def ok_len(t: str) -> bool:
    return MIN_WORDS <= len(t.split()) <= MAX_WORDS


def html_clauses(path: Path) -> list[str]:
    raw = path.read_bytes()
    try:
        raw = raw.decode("utf-8")  # avoid encoding mis-detection (mojibake) when the file is valid UTF-8
    except UnicodeDecodeError:
        pass
    soup = BeautifulSoup(raw, "lxml")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "form", "aside"]):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    out = []
    for el in root.find_all(["p", "li"]):
        if el.find(["p", "li"]):  # container, its children are visited separately
            continue
        t = clean(el.get_text(" "))
        if ok_len(t) and re.search(r"[a-z]", t):
            out.append(t)
    return out


def _paragraphs(text: str) -> list[str]:
    """Split plain text into paragraph-sized clauses (blank-line separated, else line separated)."""
    parts = re.split(r"\n\s*\n", text)
    if len(parts) < 5:  # no paragraph breaks: lines are hard-wrapped, so merge them up to sentence ends
        parts, buf = [], []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            buf.append(line)
            if re.search(r"[.!?:;][\"')\]]?$", line):
                parts.append(" ".join(buf))
                buf = []
        if buf:
            parts.append(" ".join(buf))
    return [t for t in (clean(x) for x in parts) if ok_len(t) and re.search(r"[a-z]", t)]


def pdf_clauses(path: Path) -> list[str]:
    import pymupdf  # PyMuPDF
    with pymupdf.open(path) as doc:
        return _paragraphs("\n\n".join(page.get_text() for page in doc))


def file_clauses(path: Path) -> list[str]:
    if path.suffix == ".pdf":
        return pdf_clauses(path)
    if path.suffix == ".txt":
        return _paragraphs(path.read_text(encoding="utf-8", errors="replace"))
    return html_clauses(path)


def policy_page_rows() -> list[dict]:
    rows = []
    files = [p for d in (subdir("raw"), subdir("raw", "manual")) for ext in ("html", "pdf", "txt") for p in d.glob(f"*.{ext}")]
    for p in sorted(files):
        for i, t in enumerate(file_clauses(p)):
            rows.append({"id": f"{p.stem}#{i}", "doc_id": p.stem, "text": t, "source": "policy_page"})
    log.info("policy_page: %d clauses from %d files", len(rows), len(files))
    return rows


def _read_parquet(cfg: str, split: str) -> pd.DataFrame:
    r = requests.get(HF.format(cfg=cfg, split=split), timeout=180)
    r.raise_for_status()
    return pd.read_parquet(io.BytesIO(r.content))


def unfair_tos_rows() -> list[dict]:
    rows, k = [], 0
    for split in ("train", "validation", "test"):
        df = _read_parquet("unfair_tos", split)
        for text, labels in zip(df["text"], df["labels"]):
            k += 1
            t = clean(text)
            if not ok_len(t):
                continue
            rows.append({
                "id": f"unfair_tos#{k}", "doc_id": f"unfair-tos-{split}-{k // BLOCK}", "text": t, "source": "unfair_tos",
                "public_liability": bool(UNFAIR_LIABILITY_ID in list(labels)),
            })
    log.info("unfair_tos: %d sentences", len(rows))
    return rows


def ledgar_rows(n: int) -> list[dict]:
    df = _read_parquet("ledgar", "train").sample(n=min(n, 60000), random_state=0)
    rows = []
    for i, t in enumerate(df["text"]):
        t = clean(t)
        if ok_len(t):
            rows.append({"id": f"ledgar#{i}", "doc_id": "ledgar-" + hashlib.md5(t.encode()).hexdigest()[:8], "text": t,
                         "source": "ledgar", "lm_only": True})
    log.info("ledgar: %d provisions (LM only)", len(rows))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledgar-n", type=int, default=5000)
    args = ap.parse_args()
    rows = policy_page_rows() + unfair_tos_rows() + ledgar_rows(args.ledgar_n)
    for r in rows:
        r.setdefault("label", None)
        r.setdefault("label_source", None)
        r.setdefault("lm_only", False)
    out = subdir("phase1") / "clauses.jsonl"
    save_jsonl(out, rows)
    log.info("wrote %d rows -> %s", len(rows), out)


if __name__ == "__main__":
    main()
