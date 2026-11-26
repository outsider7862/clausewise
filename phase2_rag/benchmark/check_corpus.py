"""Check that the ingested corpus still matches what the benchmark was verified against.

The gold labels were checked by hand against specific section texts (saved in review.csv as `gold_section_text`). If the raw
documents were fetched at a different time or place (a site can serve a different regional version), the ingested sections can
differ. This compares, for every benchmark question, the first gold section of the CURRENT corpus with the text the author reviewed:

    missing   the gold section id does not exist in the current corpus
    changed   the id exists but its text no longer matches what was reviewed (first 400 characters, whitespace-normalised)
    ok        same text

Run:  python -m phase2_rag.benchmark.check_corpus      (exit code 1 if anything is missing)
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

from common.logging import get_logger, save_json_with_config
from common.paths import data_root, results_dir

log = get_logger("check_corpus")
HERE = Path(__file__).parent
PREFIX = 400


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def compare(review_rows: list[dict], sections: dict[str, str]) -> dict:
    out = {"missing": [], "changed": [], "ok": []}
    for r in review_rows:
        ids = [s for s in r["gold_section_ids"].split(";") if s]
        if not ids:
            continue  # refusal questions have no gold section
        sid = ids[0]
        if sid not in sections:
            out["missing"].append({"id": r["id"], "section_id": sid})
            continue
        reviewed = norm(r["gold_section_text"].split(" || ")[0])[:PREFIX]
        if reviewed and norm(sections[sid])[:PREFIX] != reviewed:
            out["changed"].append({"id": r["id"], "section_id": sid})
        else:
            out["ok"].append({"id": r["id"], "section_id": sid})
    return out


def main() -> None:
    sections = {}
    sec_dir = data_root() / "phase2" / "sections"
    for p in sec_dir.glob("*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                sections[row["section_id"]] = row["text"]
    review = list(csv.DictReader((HERE / "review.csv").open(encoding="utf-8")))
    res = compare(review, sections)
    save_json_with_config(results_dir("phase2") / "corpus_check.json", res, {"n_sections": len(sections), "compared_prefix_chars": PREFIX})
    log.info("gold sections: %d ok, %d changed, %d missing", len(res["ok"]), len(res["changed"]), len(res["missing"]))
    for kind in ("missing", "changed"):
        if res[kind]:
            log.warning("%s: %s", kind, ", ".join(f"{x['id']}({x['section_id']})" for x in res[kind]))
    sys.exit(1 if res["missing"] else 0)


if __name__ == "__main__":
    main()
