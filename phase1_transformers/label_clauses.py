"""Label the clause pool with the teacher LLM (5 classes) and write the spot-check CSV.

Labels: Refund / Privacy / Warranty / Liability / Other. The teacher sees written definitions and
labels clauses in batches; every response is validated and unparseable batches are skipped (and
retried on the next run, since the client caches successful calls).

Outputs:
  DATA_ROOT/phase1/clauses.jsonl            updated in place (label, label_source=<model id>)
  results/phase1/data_report.json           class balance, drop counts, agreement with the public
                                            UNFAIR-ToS "limitation of liability" tag
  results/phase1/label_spotcheck.csv        50 stratified rows for manual verification (my_label blank)

Run:  python -m phase1_transformers.label_clauses [--max-rows 4000] [--smoke]
--smoke labels 20 rows with a stub teacher and touches no real files.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter

from common.llm_client import LLMClient, QuotaExhausted
from common.logging import get_logger, save_json_with_config
from common.paths import results_dir, subdir
from phase1_transformers.data import LABELS, load_jsonl, save_jsonl

log = get_logger("label_clauses")
BATCH = 20

SYSTEM = "You are a careful legal-document annotator. Reply with JSON only."
DEFINITIONS = """Assign each numbered clause from a consumer policy or terms of service exactly ONE label.

Refund    - returns, refunds, exchanges, cancellations with money back, return windows, refund eligibility, refund
            timelines and processing, fraud checks on returns.
Privacy   - collection, use, sharing, retention or security of personal data; cookies; user data rights and choices.
Warranty  - the seller's or manufacturer's promise about a PRODUCT or SERVICE: defect coverage, coverage period,
            repair/replacement, and disclaimers of warranty ("as is", no implied warranties).
Liability - ONLY clauses whose main point is to limit, exclude or allocate legal liability: damage caps, exclusion of
            indirect or consequential damages, "we are not responsible/liable for ...", indemnification.
Other     - everything else, including: arbitration and dispute resolution, governing law, termination or suspension of
            accounts, acceptable use and misuse, user representations ("you represent and warrant that ..."), changes to
            terms, account rules, payment terms, intellectual property, feature descriptions, headings and cross-references.

Rules: a clause is Liability only if limiting or excluding liability is its main purpose. A clause that merely mentions
liability in passing is not Liability. "You represent and warrant" is a promise by the user, not a Warranty. If a clause
fits several labels, choose its main purpose; if no label clearly fits, choose Other."""
PROMPT_VERSION = 2  # v1 definitions were looser and over-assigned Liability/Warranty (see data_report.json notes)


def build_prompt(batch: list[dict]) -> str:
    items = "\n".join(f"{i + 1}. {r['text']}" for i, r in enumerate(batch))
    return (
        f"{DEFINITIONS}\n\nClauses:\n{items}\n\n"
        'Return JSON: {"labels": [{"i": 1, "label": "Refund|Privacy|Warranty|Liability|Other"}, ...]} '
        f"with exactly {len(batch)} entries."
    )


def parse_labels(text: str, n: int) -> dict[int, str] | None:
    try:
        data = json.loads(text)["labels"]
        out = {int(d["i"]): d["label"] for d in data if d.get("label") in LABELS and 1 <= int(d["i"]) <= n}
    except (ValueError, KeyError, TypeError):
        return None
    return out or None


class _StubTeacher:  # smoke mode only: no network, deterministic
    model = "stub-teacher"

    def complete(self, prompt, system=None, json_mode=False, temperature=None):
        n = int(prompt.rsplit("exactly ", 1)[1].split()[0])
        text = json.dumps({"labels": [{"i": i + 1, "label": LABELS[i % 5]} for i in range(n)]})
        return type("C", (), {"text": text, "model": self.model})()


def select_todo(rows: list[dict], relabel: set[str], max_rows: int, rng: random.Random) -> list[dict]:
    """Unlabelled rows, or (with `relabel`) rows whose label is in the set and was not yet made with the
    current PROMPT_VERSION. Domain-matched policy pages first, then a seeded shuffle of ToS sentences."""
    tag = f"|v{PROMPT_VERSION}"
    if relabel:
        todo = [r for r in rows if not r["lm_only"] and r["label"] in relabel and tag not in (r.get("label_source") or "")]
    else:
        todo = [r for r in rows if not r["lm_only"] and r["label"] is None]
    pages = [r for r in todo if r["source"] == "policy_page"]
    others = [r for r in todo if r["source"] != "policy_page"]
    rng.shuffle(others)
    return (pages + others)[:max_rows]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rows", type=int, default=4000, help="max clauses to label (policy pages first)")
    ap.add_argument("--model", default=None, help="override the teacher model ID (e.g. a second Groq model with its own quota)")
    ap.add_argument("--relabel", default="", help="comma-separated labels to re-label with the current definitions, e.g. Liability,Warranty")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        from phase1_transformers.data import synthetic_clauses
        rows = [dict(r, source="policy_page", lm_only=False, label=None) for r in synthetic_clauses(20)]
        teacher = _StubTeacher()
        out_json, rep_dir = None, subdir("smoke", "label")
    else:
        out_json = subdir("phase1") / "clauses.jsonl"
        rows = load_jsonl(out_json)
        teacher = LLMClient("teacher", model=args.model)
        rep_dir = results_dir("phase1")

    # labelling order: domain-matched policy pages first, then a seeded shuffle of ToS sentences
    rng = random.Random(0)
    relabel = {x.strip() for x in args.relabel.split(",") if x.strip()}
    bad = relabel - set(LABELS)
    if bad:
        raise SystemExit(f"--relabel: unknown labels {sorted(bad)}")
    todo = select_todo(rows, relabel, args.max_rows, rng)

    failed = 0
    for i in range(0, len(todo), BATCH):
        batch = todo[i : i + BATCH]
        try:
            resp = teacher.complete(build_prompt(batch), SYSTEM, json_mode=True, temperature=0.0)
        except QuotaExhausted as e:
            log.warning("daily quota reached after %d/%d clauses; saving. Re-run later or pass --model. (%s)", i, len(todo), str(e)[:120])
            break
        got = parse_labels(resp.text, len(batch))
        if got is None:
            failed += 1
            continue
        for j, r in enumerate(batch):
            if j + 1 in got:
                r["label"], r["label_source"] = got[j + 1], f"{teacher.model}|v{PROMPT_VERSION}"
        if (i // BATCH) % 10 == 0:
            log.info("labelled %d/%d", min(i + BATCH, len(todo)), len(todo))
            if out_json:
                save_jsonl(out_json, rows)  # periodic save so a quota stop loses nothing

    labelled = [r for r in rows if r["label"] in LABELS]
    balance = Counter(r["label"] for r in labelled)
    pub = [r for r in labelled if r.get("public_liability")]
    report = {
        "teacher_model": teacher.model,
        "label_sources": dict(Counter(r.get("label_source") for r in labelled)),  # rows per labelling model (runs can mix models)
        "n_labelled": len(labelled),
        "class_balance": dict(balance),
        "failed_batches": failed,
        "public_liability_rows": len(pub),
        "teacher_agrees_on_public_liability": (sum(r["label"] == "Liability" for r in pub) / len(pub)) if pub else None,
    }
    save_json_with_config(rep_dir / "data_report.json", report, {"batch": BATCH, "max_rows": args.max_rows, "relabel": sorted(relabel), "prompt_version": PROMPT_VERSION, "smoke": args.smoke})
    if out_json:
        save_jsonl(out_json, rows)

    # stratified 50-row spot check for manual verification
    spot, per = [], 10
    for lab in LABELS:
        pool = [r for r in labelled if r["label"] == lab]
        rng.shuffle(pool)
        spot += pool[:per]
    with (rep_dir / "label_spotcheck.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "text", "teacher_label", "label_source", "my_label"])
        for r in spot:
            w.writerow([r["id"], r["text"], r["label"], r.get("label_source"), ""])
    log.info("class balance: %s | failed batches: %d | spot-check rows: %d", dict(balance), failed, len(spot))


if __name__ == "__main__":
    main()
