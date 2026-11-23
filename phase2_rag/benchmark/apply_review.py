"""Apply the author's hand review (review.csv) to test.jsonl / dev.jsonl.

In review.csv, for every row fill:
    verified(yes/no)   yes = you checked question, gold section and gold answer and they are right
                       drop = remove this question from the benchmark
                       anything else / blank = stays unverified (and the final evaluation refuses it)
    fixed_question / fixed_eligibility / fixed_gold_answer   optional corrections (leave blank to keep the draft)
    notes              free text, kept in the jsonl for the record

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


def apply_review(rows: list[dict], review: dict[str, dict]) -> tuple[list[dict], dict]:
    out, stats = [], Counter()
    for r in rows:
        rv = review.get(r["id"])
        if rv is None:
            stats["no_review_row"] += 1
            out.append(r)
            continue
        flag = rv.get("verified(yes/no)", "").strip().lower()
        if flag == "drop":
            stats["dropped"] += 1
            continue
        r = dict(r)
        if rv.get("fixed_question", "").strip():
            r["question"] = rv["fixed_question"].strip(); stats["question_fixed"] += 1
        fe = rv.get("fixed_eligibility", "").strip()
        if fe:
            if fe not in ELIGIBILITY:
                raise ValueError(f"{r['id']}: fixed_eligibility {fe!r} is not one of {ELIGIBILITY}")
            r["gold_eligibility"] = fe; stats["eligibility_fixed"] += 1
        if rv.get("fixed_gold_answer", "").strip():
            r["gold_answer"] = rv["fixed_gold_answer"].strip(); stats["answer_fixed"] += 1
        r["verified"] = flag in YES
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
