"""Download the raw policy documents listed in corpus/sources.csv.

Raw files go to DATA_ROOT/raw/<doc_id>.<ext> (never committed). Pages that block automated
fetching or need JS rendering are reported so they can be saved by hand into
DATA_ROOT/raw/manual/<doc_id>.<ext>; the ingest step prefers files found there.

Usage:
    python -m phase2_rag.fetch            # fetch everything missing
    python -m phase2_rag.fetch --only daraz-returns spotify-terms
    python -m phase2_rag.fetch --smoke    # fetch the first 2 rows only
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from datetime import date
from pathlib import Path

import requests

from common.logging import get_logger
from common.paths import subdir

log = get_logger("fetch")
SOURCES = Path(__file__).parent / "corpus" / "sources.csv"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; policy-research-bot/0.1; academic course project)",
    "Accept-Language": "en",
}
MIN_BYTES = 2_000  # smaller than this is almost certainly a block page or empty shell
MIN_TEXT_CHARS = 3_000  # visible text below this means a JS-rendered shell, not the policy


def read_sources() -> list[dict]:
    with SOURCES.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_sources(rows: list[dict]) -> None:
    with SOURCES.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def visible_text_len(html: bytes) -> int:
    """Length of the human-visible text, ignoring scripts/styles/tags."""
    h = html.decode("utf-8", errors="ignore")
    h = re.sub(r"(?is)<(script|style|noscript).*?</\1>", "", h)
    return len(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", h)).strip())


def fetch_one(row: dict, raw_dir: Path, manual_dir: Path) -> str:
    ext = "pdf" if row["format"] == "pdf" else "html"
    target = raw_dir / f"{row['doc_id']}.{ext}"
    if list(manual_dir.glob(f"{row['doc_id']}.*")):
        return "manual"
    if target.exists() and target.stat().st_size >= MIN_BYTES:
        if ext == "pdf" or visible_text_len(target.read_bytes()) >= MIN_TEXT_CHARS:
            return "cached"
        target.unlink()  # earlier download was an empty shell
    try:
        r = requests.get(row["url"], headers=HEADERS, timeout=60, allow_redirects=True)
    except requests.RequestException as e:
        return f"error: {type(e).__name__}"
    if r.status_code != 200:
        return f"http {r.status_code}"
    if len(r.content) < MIN_BYTES:
        return f"too small ({len(r.content)} bytes)"
    if ext == "pdf" and not r.content.startswith(b"%PDF"):
        return "not a pdf (blocked or redirected)"
    if ext == "html" and visible_text_len(r.content) < MIN_TEXT_CHARS:
        return f"js-rendered or blocked ({visible_text_len(r.content)} visible chars)"
    target.write_bytes(r.content)
    return "ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="doc_ids to fetch")
    ap.add_argument("--smoke", action="store_true", help="first 2 rows only")
    args = ap.parse_args()

    rows = read_sources()
    todo = [r for r in rows if not args.only or r["doc_id"] in args.only]
    todo = [r for r in todo if r.get("status", "ok") == "ok"]  # "unavailable" / "wrong_page" rows are recorded, not retried
    if args.smoke:
        todo = todo[:2]

    raw_dir, manual_dir = subdir("raw"), subdir("raw", "manual")
    report: dict[str, str] = {}
    for row in todo:
        status = fetch_one(row, raw_dir, manual_dir)
        report[row["doc_id"]] = status
        log.info("%-32s %s", row["doc_id"], status)
        if status in ("ok", "cached", "manual"):
            row["retrieved_on"] = row["retrieved_on"] or date.today().isoformat()
        else:
            row["retrieved_on"] = ""
        time.sleep(1.0)

    if not args.smoke:
        write_sources(rows)
    (raw_dir / "fetch_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    failed = [d for d, s in report.items() if s not in ("ok", "cached", "manual")]
    if failed:
        log.warning("Save these by hand into %s: %s", manual_dir, ", ".join(failed))


if __name__ == "__main__":
    main()
