"""Apply the author's hand review (review.csv) to test.jsonl / dev.jsonl.

For every row, `verified(yes/no)` means:
    yes    checked, and question, gold section and gold answer are right as drafted
    no     the draft was wrong. If any `fixed_*` cell is filled the row is VERIFIED AFTER CORRECTION; with no fix it stays
           unverified (and the final evaluation refuses it)
    drop   remove the question from the benchmark
Corrections (all optional, blank = keep the draft):
    fixed_question, fixed_eligibility, fixed_gold_answer
    fixed_gold_conditions, fixed_gold_exceptions    items separated by " | "; the word NONE clears the list
    fixed_gold_section_ids, fixed_tags              items separated by ";"; NONE clears the list
    fixed_trap_section_id                           NONE removes the cross-company trap section
    notes                                           free text, kept in the jsonl for the record

Run:  python -m phase2_rag.benchmark.apply_review
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from common.logging import get_logger
from phase2_rag.schema import ELIGIBILITY

log = get_logger("review")
HERE = Path(__file__).parent
YES = {"yes", "y", "true", "1", "ok"}
FLAG = "verified(yes/no)"
FIXES = ["fixed_question", "fixed_eligibility", "fixed_gold_answer", "fixed_gold_conditions", "fixed_gold_exceptions",
         "fixed_gold_section_ids", "fixed_tags", "fixed_trap_section_id"]


def _items(cell: str, sep: str) -> list[str]:
    cell = cell.strip()
    return [] if cell.upper() == "NONE" else [x.strip() for x in cell.split(sep) if x.strip()]


def apply_review(rows: list[dict], review: dict[str, dict]) -> tuple[list[dict], dict]:
    out, stats = [], Counter()
    for r in rows:
        rv = review.get(r["id"])
        if rv is None:
            stats["no_review_row"] += 1
            out.append(r)
            continue
        flag = rv.get(FLAG, "").strip().lower()
        if flag == "drop":
            stats["dropped"] += 1
            continue
        r = dict(r)
        has_fix = any(rv.get(c, "").strip() for c in FIXES)
        if rv.get("fixed_question", "").strip():
            r["question"] = rv["fixed_question"].strip(); stats["question_fixed"] += 1
        fe = rv.get("fixed_eligibility", "").strip()
        if fe:
            if fe not in ELIGIBILITY:
                raise ValueError(f"{r['id']}: fixed_eligibility {fe!r} is not one of {ELIGIBILITY}")
            r["gold_eligibility"] = fe; stats["eligibility_fixed"] += 1
        if rv.get("fixed_gold_answer", "").strip():
            r["gold_answer"] = rv["fixed_gold_answer"].strip(); stats["answer_fixed"] += 1
        for col, key, sep in (("fixed_gold_conditions", "gold_conditions", " | "), ("fixed_gold_exceptions", "gold_exceptions", " | "),
                              ("fixed_gold_section_ids", "gold_section_ids", ";"), ("fixed_tags", "tags", ";")):
            if rv.get(col, "").strip():
                r[key] = _items(rv[col], sep); stats[f"{key}_fixed"] += 1
        trap = rv.get("fixed_trap_section_id", "").strip()
        if trap:
            if trap.upper() == "NONE":
                r.pop("trap_section_id", None)
            else:
                r["trap_section_id"] = trap
            stats["trap_fixed"] += 1
        r["verified"] = flag in YES or (flag == "no" and has_fix)
        r["notes"] = rv.get("notes", "").strip()
        stats["verified" if r["verified"] else "unverified"] += 1
        out.append(r)
    return out, dict(stats)


def main() -> None:
    review = {r["id"]: r for r in csv.DictReader((HERE / "review.csv").open(encoding="utf-8"))}
    for split in ("test", "dev"):
        path = HERE / f"{split}.jsonl"
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        out, stats = apply_review(rows, review)
        path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
        comp = {t: sum(x["type"] == t for x in out) for t in ("eligibility", "informational", "should_refuse")}
        elig = Counter(x["gold_eligibility"] for x in out if x["type"] == "eligibility")
        log.info("%s: %d questions %s eligibility labels %s | %s", split, len(out), comp, dict(elig), stats)


if __name__ == "__main__":
    main()
