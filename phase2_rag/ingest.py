"""Parse the raw policy documents into structured sections.

Input : DATA_ROOT/raw/<doc_id>.html and DATA_ROOT/raw/manual/<doc_id>.{html,pdf,txt} (manual wins)
Output: DATA_ROOT/phase2/sections/<doc_id>.jsonl   one section per line:
            doc_id, company, policy_type, section_id, section_path, page, text
        results/phase2/parse_quality.json          per-document parse-quality report

IDs (decided up front, stable across chunking configs):
    doc_id      lowercase slug from sources.csv, e.g. daraz-returns
    section_id  "<doc_id>/<clause number or heading slug>", e.g. zoom-terms/4.3 or amazon-returns/late-fee

Parsing is deliberately generic (headings from tags, font style or text patterns; numbered clauses; ALL-CAPS
lead-ins). Page chrome (menus, cookie banners, "Back to top", footers) and personal data that a logged-in
browser puts into saved pages ("Deliver to <name> <city>") are removed and counted in the quality report,
because parsing noise is error-analysis material.

Run:  python -m phase2_rag.ingest [--only doc_id ...]
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from common.logging import get_logger, save_json_with_config
from common.paths import results_dir, subdir

log = get_logger("ingest")
SOURCES = Path(__file__).parent / "corpus" / "sources.csv"
MAX_SECTION_ID_LEN = 70


# ------------------------------------------------------------------------------------------- text cleaning
_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)


def normalize(text: str) -> str:
    """Unicode NFC, drop zero-width and soft-hyphen characters, unify spaces, collapse whitespace."""
    text = unicodedata.normalize("NFC", text).translate(_ZERO_WIDTH)
    text = text.replace("\xa0", " ").replace(" ", " ").replace(" ", " ")
    return " ".join(text.split())


def dehyphenate(text: str) -> str:
    """Join words split across lines ('refund-\\nable' -> 'refundable') but keep real hyphens ('non-refundable')."""
    return re.sub(r"(\w)-\n(\s*)([a-z])", r"\1\3", text)


# Words that only appear in navigation, headers and footers. A block with three or more of them is chrome.
CHROME_VOCAB = [
    "back to top", "all help topics", "was this information helpful", "browsing history", "gift cards", "registry",
    "buy again", "account & lists", "returns & orders", "customer service", "prime video", "search amazon",
    "sign in", "skip to main content", "cookie preferences", "cookie settings", "privacy choices", "your ads",
    "help center", "contact us", "follow us", "subscribe", "newsletter", "site map", "sitemap", "terms of use",
    "privacy policy", "my account", "cart", "wish list", "store locator", "find a store", "feedback",
    "quick solutions", "track or cancel orders", "manage prime", "payment settings", "carrier info",
]
CHROME_SUBSTR = [
    "back to top", "was this information helpful", "cookie preferences", "manage cookie", "accept all cookies",
    "this site is protected by recaptcha", "skip to main content", "do not sell or share",
]
PII_HEADER = [  # the shapes a signed-in shop header takes; running legal prose ("we will deliver to you") must not match
    re.compile(r"^\s*deliver(?:ing)? to\b", re.I),
    re.compile(r"^\s*hello,?\s", re.I),
    re.compile(r"\bsigned in as\b", re.I),
]
FOOTER_START = re.compile(r"^\s*(?:©|copyright\s*©)\s*(?:19|20)\d\d", re.I)


JUNK_EXACT = {"undefined", "null", "nan", "none"}


def chrome_reason(text: str, heading: bool = False) -> str | None:
    """Return why a block is page chrome / personal data, or None if it looks like policy content.
    `heading=True` skips the 'menu_like' rule: real headings are short runs of Capitalised Words by nature."""
    low = text.lower()
    n = len(text.split())
    if low.strip() in JUNK_EXACT:
        return "junk"
    if (n < 40 and any(p.search(text) for p in PII_HEADER)) or (n < 120 and "deliver to" in low and re.search(r"\b\d{5}\b", text)):
        return "personal_data"
    if FOOTER_START.match(text) or (n < 25 and "all rights reserved" in low):
        return "footer"
    if any(s in low for s in CHROME_SUBSTR) and n < 60:
        return "chrome_phrase"
    if sum(1 for v in CHROME_VOCAB if v in low) >= 3 and n < 80:
        return "navigation"
    words = text.split()
    letters = [c for c in text if c.isalpha()]
    all_caps = bool(letters) and sum(c.isupper() for c in letters) / len(letters) > 0.8  # ALL-CAPS legal text (disclaimers, liability caps) is content
    if not heading and not all_caps and len(words) >= 8 and not re.search(r"[.;:!?]", text.strip()[:-1] if text.strip().endswith("?") else text):
        cap = sum(w[:1].isupper() for w in words) / len(words)
        if cap > 0.7:
            return "menu_like"  # long run of Capitalised Words with no sentence punctuation
    return None


# ------------------------------------------------------------------------------------------- headings
NUMBERED = re.compile(r"^(?P<num>\d+(?:\.\d+)*)[.)]?\s+(?P<title>\S.*)$")
INLINE_NUMBERED = re.compile(
    r"^(?P<num>\d+(?:\.\d+)*)\.?\s+(?P<title>[A-Z][^.!?:]{2,80}?)\s*[.:]\s+(?P<rest>[A-Z“\"(].+)$"
)
INLINE_LETTERED = re.compile(
    r"^(?P<mark>\(?(?:[a-z]|[ivx]{1,4})[.)])\s+(?P<title>[A-Z][^.!?:]{2,80}?)\s*[.:]\s+(?P<rest>[A-Z\u201c\"(].+)$"
)
INLINE_CAPS = re.compile(r"^(?P<title>[A-Z][A-Z0-9 &,/'’-]{4,70}?)\s+(?P<rest>[A-Z][a-z].+)$")
TERMINAL = re.compile(r"[.!?;,:]$")


def split_inline_heading(text: str) -> tuple[str, str] | None:
    """Detect '4.3 Liability for Content . Under ...', 'a. Agreement to Arbitration. By ...' or 'ELECTRONIC COMMUNICATIONS When ...'."""
    m = INLINE_NUMBERED.match(text)
    if m and len(m.group("title").split()) <= 10:
        return f"{m.group('num')} {m.group('title').strip()}", m.group("rest")
    m = INLINE_LETTERED.match(text)
    if m and len(m.group("title").split()) <= 10:
        return f"{m.group('mark')} {m.group('title').strip()}", m.group("rest")
    m = INLINE_CAPS.match(text)
    if m:
        title = m.group("title").strip()
        letters = [c for c in title if c.isalpha()]
        if len(letters) >= 4 and title.upper() == title and len(title.split()) <= 8:
            return title.title() if len(title) > 3 else title, m.group("rest")
    return None


_SMALL = {"a", "an", "and", "or", "of", "the", "to", "in", "on", "for", "with", "by", "at", "from", "your", "our", "is", "are"}


def titlecase_ratio(text: str) -> float:
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z'\u2019&-]*", text) if w.lower() not in _SMALL]
    return sum(w[0].isupper() for w in words) / len(words) if words else 0.0


def promote_title_lines(blocks: list["Block"]) -> int:
    """For documents whose headings are not marked up (plain spans/divs/text): a short, unpunctuated, Title-Case
    line directly followed by a prose paragraph is a heading. Returns how many were promoted."""
    n = 0
    for i, b in enumerate(blocks[:-1]):
        nxt = blocks[i + 1]
        if (b.kind == "para" and looks_like_heading_text(b.text, 8) and titlecase_ratio(b.text) >= 0.6
                and nxt.kind == "para" and len(nxt.text.split()) >= 10 and not b.text.endswith(":")):
            b.kind, b.level = "heading", None
            n += 1
    return n


def numbered_depth(title: str) -> int | None:
    m = NUMBERED.match(title)
    return m.group("num").count(".") + 1 if m else None


def looks_like_heading_text(text: str, max_words: int = 14) -> bool:
    """Short, no sentence-ending punctuation (a question mark is allowed: FAQ-style headings)."""
    words = text.split()
    if not 1 <= len(words) <= max_words:
        return False
    if TERMINAL.search(text) and not text.endswith("?"):
        return False
    return bool(re.search(r"[A-Za-z]", text))


def slugify(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")[:MAX_SECTION_ID_LEN] or "section"


# ------------------------------------------------------------------------------------------- blocks
@dataclass
class Block:
    text: str
    kind: str  # "heading" | "para" | "li"
    level: int | None = None  # heading level (1 = top); None = infer from numbering
    page: int = 1


_LEAF_BLOCKS = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "tr", "dt", "dd", "blockquote", "pre", "div", "td", "th"]


def html_blocks(path: Path) -> list[Block]:
    from bs4 import BeautifulSoup

    raw = path.read_bytes()
    try:
        raw = raw.decode("utf-8")  # avoid encoding mis-detection (mojibake) when the file is valid UTF-8
    except UnicodeDecodeError:
        pass
    soup = BeautifulSoup(raw, "lxml")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "form", "aside", "svg", "iframe", "button"]):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    block_names = set(_LEAF_BLOCKS)
    out: list[Block] = []
    for el in root.find_all(_LEAF_BLOCKS):
        if el.name in ("td", "th") and el.find_parent("tr") is not None:
            continue  # a table row is emitted as one block
        if el.find(sorted(block_names - {"td", "th"} if el.name == "tr" else block_names)):
            continue  # container: its children are visited on their own
        if el.name == "tr":
            text = normalize(" | ".join(c.get_text(" ") for c in el.find_all(["td", "th"])))
        else:
            text = normalize(el.get_text(" "))
        if not text:
            continue
        if el.name[0] == "h" and el.name[1:].isdigit():
            out.append(Block(text, "heading", int(el.name[1])))
        elif el.name == "li":
            out.append(Block(text, "li"))
        elif looks_like_heading_text(text, 12) and el.name in ("p", "div") and _is_bold_only(el):
            out.append(Block(text, "heading", None))
        else:
            out.append(Block(text, "para"))
    return out


def _is_bold_only(el) -> bool:
    """True when the whole text of a <p>/<div> sits inside <strong>/<b> (a common heading idiom)."""
    inner = "".join(t.get_text(" ") for t in el.find_all(["strong", "b"]))
    return bool(inner.strip()) and normalize(inner) == normalize(el.get_text(" "))


def txt_blocks(path: Path) -> list[Block]:
    """Plain-text copies come in two shapes. Web copy/paste has one page element per line (most long lines end
    in a full stop): every line is its own block. Hard-wrapped text keeps paragraphs separated by blank lines."""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines_all = [normalize(x) for x in text.splitlines() if normalize(x)]
    long_lines = [ln for ln in lines_all if len(ln.split()) >= 6]
    per_line = bool(long_lines) and sum(bool(TERMINAL.search(ln)) for ln in long_lines) / len(long_lines) >= 0.7
    out: list[Block] = []
    if per_line:
        for ln in lines_all:
            if re.match(r"^[-*\u2022]\s+", ln):
                out.append(Block(re.sub(r"^[-*\u2022]\s+", "", ln), "li"))
            else:
                out.append(Block(ln, "heading" if looks_like_heading_text(ln, 12) and titlecase_ratio(ln) >= 0.5 else "para"))
        return out
    for p in re.split(r"\n\s*\n", text):
        lines = [normalize(x) for x in p.splitlines() if normalize(x)]
        if not lines:
            continue
        if len(lines) == 1 and looks_like_heading_text(lines[0]):
            out.append(Block(lines[0], "heading", None))
        else:
            out.append(Block(normalize(dehyphenate("\n".join(lines))), "para"))
    return out


def pdf_blocks(path: Path) -> list[Block]:
    import pymupdf

    doc = pymupdf.open(path)
    sizes: collections.Counter = collections.Counter()
    for pg in doc:
        for b in pg.get_text("dict")["blocks"]:
            for ln in b.get("lines", []):
                for s in ln["spans"]:
                    sizes[round(s["size"], 1)] += len(s["text"])
    body = sizes.most_common(1)[0][0] if sizes else 12.0

    pages: list[list[tuple[str, bool, float]]] = []  # per page: lines as (text, is_heading_style, size)
    para_breaks: list[list[bool]] = []
    for pg in doc:
        lines, breaks = [], []
        for b in pg.get_text("dict")["blocks"]:
            if b["type"] != 0:
                continue
            first = True
            for ln in b["lines"]:
                text = "".join(s["text"] for s in ln["spans"])
                if not normalize(text):
                    continue
                size = max(s["size"] for s in ln["spans"])
                bold = all((s["flags"] & 16) or "bold" in s["font"].lower() for s in ln["spans"] if s["text"].strip())
                styled = size >= body * 1.12 or (bold and size >= body * 0.95)
                lines.append((normalize(text), styled, round(size, 1)))
                breaks.append(first)  # first line of a PyMuPDF block starts a new paragraph
                first = False
        pages.append(lines)
        para_breaks.append(breaks)

    # repeated headers/footers: the same first/last lines on at least half of a multi-page document
    drop: set[str] = set()
    if len(pages) >= 3:
        cnt: collections.Counter = collections.Counter()
        for lines in pages:
            for t, _, _ in lines[:2] + lines[-2:]:
                cnt[re.sub(r"\d+", "#", t.lower())] += 1
        drop = {t for t, c in cnt.items() if c >= max(2, len(pages) // 2)}

    heading_sizes = sorted({s for lines in pages for t, st, s in lines if st and s > body}, reverse=True)
    out: list[Block] = []
    for pno, (lines, breaks) in enumerate(zip(pages, para_breaks), start=1):
        buf: list[str] = []

        def flush():
            if buf:
                out.append(Block(normalize(dehyphenate("\n".join(buf))), "para", None, pno))
                buf.clear()

        for (text, styled, size), brk in zip(lines, breaks):
            if re.sub(r"\d+", "#", text.lower()) in drop or re.fullmatch(r"(page\s*)?\d+(\s*(of|/)\s*\d+)?", text.lower()):
                continue
            if styled and looks_like_heading_text(text):
                flush()
                lvl = 1 + sum(1 for hs in heading_sizes if hs > size)
                out.append(Block(text, "heading", lvl, pno))
            else:
                if brk:
                    flush()
                buf.append(text)
        flush()
    return out


# ------------------------------------------------------------------------------------------- sections
@dataclass
class Section:
    section_id: str
    section_path: str
    page: int
    text: str


def sectionize(blocks: list[Block], doc_id: str, fallback_title: str, stats: collections.Counter) -> list[Section]:
    """Turn a flat block stream into sections: one per heading, text = the paragraphs beneath it."""
    stack: list[tuple[int, str, str]] = []  # (level, title, key)
    cur_title_path = fallback_title
    cur_page = 1
    cur: list[str] = []
    sections: list[Section] = []
    used: collections.Counter = collections.Counter()

    def key_for(title: str, parent_key: str = "") -> str:
        m = NUMBERED.match(title)
        if m:
            return m.group("num")
        m = re.match(r"^\(?([a-z]|[ivx]{1,4})[.)]\s+\S", title)
        if m and parent_key and re.match(r"^\d", parent_key):  # a. under section 2 -> 2.a
            return f"{parent_key}.{m.group(1)}"
        return slugify(title)

    def emit(path_titles: list[str], page: int, lines: list[str], key: str = "") -> None:
        text = "\n".join(lines).strip()
        if len(text.split()) < 3:
            if text:
                stats["dropped_tiny_sections"] += 1
            return
        leaf = path_titles[-1] if path_titles else fallback_title
        key = key or key_for(leaf)
        used[key] += 1
        sid = f"{doc_id}/{key}" + (f"-{used[key]}" if used[key] > 1 else "")
        sections.append(Section(sid, " > ".join(path_titles) if path_titles else fallback_title, page, text))

    titles: list[str] = []
    cur_key = ""

    def open_heading(title: str, level: int | None, page: int) -> None:
        nonlocal cur, cur_page, titles, cur_key
        emit(titles, cur_page, cur, cur_key)
        cur, cur_page = [], page
        lettered = bool(re.match(r"^\(?([a-z]|[ivx]{1,4})[.)]\s+\S", title))
        if level is not None:
            depth = level
        elif lettered and stack:  # a. b. c. are siblings; the first one nests under the numbered section above it
            top_is_letter = bool(re.match(r"^\(?([a-z]|[ivx]{1,4})[.)]\s", stack[-1][1]))
            depth = stack[-1][0] if top_is_letter else stack[-1][0] + 1
        else:
            depth = numbered_depth(title) or (stack[-1][0] if stack else 1)
        while stack and stack[-1][0] >= depth:
            stack.pop()
        parent_key = next((k for _, _, k in reversed(stack) if re.fullmatch(r"\d+(?:\.\d+)*", k)), "")
        cur_key = key_for(title, parent_key)
        stack.append((depth, title, cur_key))
        titles = [t for _, t, _ in stack]
        stats["headings"] += 1

    for b in blocks:
        reason = chrome_reason(b.text, heading=b.kind == "heading")
        if reason:
            stats[f"dropped_{reason}"] += 1
            # never store the text of a personal-data block (it is the signed-in user's name or location)
            stats.setdefault("_samples", []).append((reason, "[redacted]" if reason == "personal_data" else b.text[:90]))
            continue
        if b.kind == "heading":
            open_heading(b.text, b.level, b.page)
            continue
        inline = split_inline_heading(b.text) if b.kind == "para" else None
        if inline:
            open_heading(inline[0], None, b.page)
            stats["inline_headings"] += 1
            cur.append(inline[1])
        else:
            cur.append(("- " + b.text) if b.kind == "li" else b.text)
            if not cur_page:
                cur_page = b.page
    emit(titles, cur_page, cur, cur_key)
    return sections


def find_raw(doc_id: str, raw: Path, manual: Path) -> Path | None:
    for d in (manual, raw):  # a manually saved copy wins over the downloaded one
        for ext in ("pdf", "html", "txt"):
            p = d / f"{doc_id}.{ext}"
            if p.exists():
                return p
    return None


def ingest_one(row: dict, path: Path) -> tuple[list[dict], dict]:
    stats: collections.Counter = collections.Counter()
    parser = {".html": html_blocks, ".pdf": pdf_blocks, ".txt": txt_blocks}[path.suffix]
    blocks = parser(path)
    # consecutive duplicate blocks (repeated menus, doubled headings) are noise
    dedup = [b for i, b in enumerate(blocks) if i == 0 or (b.text, b.kind) != (blocks[i - 1].text, blocks[i - 1].kind)]
    stats["blocks_removed_duplicate"] = len(blocks) - len(dedup)
    words = sum(len(b.text.split()) for b in dedup)
    if sum(b.kind == "heading" for b in dedup) < words / 500:  # fewer than 1 heading per 500 words: headings are not marked up
        stats["promoted_title_lines"] = promote_title_lines(dedup)
    title = f"{row['company']} {row['policy_type']}"
    secs = sectionize(dedup, row["doc_id"], title, stats)
    samples = stats.pop("_samples", [])
    out = [
        {"doc_id": row["doc_id"], "company": row["company"], "policy_type": row["policy_type"], "section_id": s.section_id,
         "section_path": s.section_path, "page": s.page, "text": s.text}
        for s in secs
    ]
    words = [len(s["text"].split()) for s in out]
    report = {
        "file": path.name, "source_dir": path.parent.name, "format": path.suffix[1:], "blocks": len(dedup),
        "sections": len(out), "words": sum(words), "mean_words_per_section": round(sum(words) / max(len(words), 1), 1),
        "max_section_words": max(words, default=0), "headings_detected": stats.get("headings", 0),
        "inline_headings": stats.get("inline_headings", 0), "promoted_title_lines": stats.get("promoted_title_lines", 0), "dropped": {k[8:]: v for k, v in stats.items() if k.startswith("dropped_")},
        "dropped_examples": samples[:6], "duplicate_blocks_removed": stats["blocks_removed_duplicate"], "warnings": [],
    }
    w = report["warnings"]
    if len(out) <= 3:
        w.append("few sections: headings not detected")
    if report["max_section_words"] > 1500:
        w.append("very long section(s): chunking will split them")
    if report["words"] < 500:
        w.append("very little text extracted")
    return out, report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="doc_ids to ingest")
    args = ap.parse_args()
    raw, manual = subdir("raw"), subdir("raw", "manual")
    out_dir = subdir("phase2", "sections")
    if not args.only:
        for stale in out_dir.glob("*.jsonl"):  # a full run owns the folder: drop outputs of documents that are now excluded
            stale.unlink()
    rows = list(csv.DictReader(SOURCES.open(encoding="utf-8")))
    report, missing, excluded = {}, [], {}
    for row in rows:
        if args.only and row["doc_id"] not in args.only:
            continue
        if row.get("status", "ok") != "ok":  # recorded in sources.csv: not obtainable, or the fetched page was not the policy
            excluded[row["doc_id"]] = row["status"]
            continue
        path = find_raw(row["doc_id"], raw, manual)
        if path is None:
            missing.append(row["doc_id"])
            continue
        secs, rep = ingest_one(row, path)
        (out_dir / f"{row['doc_id']}.jsonl").write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in secs) + "\n", encoding="utf-8")
        report[row["doc_id"]] = rep
        log.info("%-30s %-5s sections=%4d words=%7d %s", row["doc_id"], path.suffix[1:], rep["sections"], rep["words"], "; ".join(rep["warnings"]))
    save_json_with_config(results_dir("phase2") / "parse_quality.json", {"documents": report, "missing_documents": missing, "excluded_documents": excluded},
                          {"n_documents": len(report)})
    log.info("ingested %d documents; excluded by status: %s; no file: %s", len(report), excluded, missing)


if __name__ == "__main__":
    main()
