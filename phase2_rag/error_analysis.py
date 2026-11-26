"""Root-cause error analysis of a generation run (the per-question records written by `evaluate generate`).

The headline metrics say HOW OFTEN the system fails; this says WHY. It separates failures that look alike in the metrics:

  * prediction mix        which verdicts the model actually uses on answerable questions (a model that only says Yes or
                          refuses is not discriminating, whatever its accuracy)
  * false refusals        split into the retrieval gate (tau) vs the model's own refusal, and whether the gold section was
                          in the context the model saw (a refusal WITH the evidence present is a generation failure)
  * citations             the strict invented-id rate, and how much of it is only formatting: ids written with square
                          brackets that exist once the brackets are removed
  * schema failures       which rule broke, and how many answers were degraded to the fixed fallback because of it
  * refusal behaviour     which unanswerable questions slipped past the gate, and what the model then did

Run:  python -m phase2_rag.error_analysis --records results/phase2/base_test.jsonl --split test --name base_test
Writes results/phase2/<name>_error_analysis.json and .md
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from common.logging import get_logger, save_json_with_config
from common.paths import results_dir
from common.tables import to_markdown
from phase2_rag.evaluate import load_benchmark, predicted_eligibility

log = get_logger("error_analysis")


def _gold_in_context(rec: dict, gold: set[str]) -> bool:
    return any(set(h["section_ids"]) & gold for h in rec["retrieved"])


def analyse(records: list[dict], bench: list[dict]) -> dict:
    by_id = {b["id"]: b for b in bench}
    answerable = [r for r in records if by_id[r["id"]]["type"] != "should_refuse"]
    refuse = [r for r in records if by_id[r["id"]]["type"] == "should_refuse"]
    pred = {r["id"]: predicted_eligibility(r) for r in records}

    verdict_given = [r for r in answerable if pred[r["id"]] not in ("InsufficientEvidence", "Invalid")]
    refused = [r for r in answerable if pred[r["id"]] == "InsufficientEvidence"]
    gate_refused = [r for r in refused if r.get("gate_refused")]
    in_ctx = [r for r in refused if _gold_in_context(r, set(by_id[r["id"]]["gold_section_ids"]))]

    cited = invented = bracket_only = 0
    for r in records:
        retrieved = {h["chunk_id"] for h in r["retrieved"]}
        for c in r.get("cited", []):
            cited += 1
            if c in retrieved:
                continue
            invented += 1
            bracket_only += c.strip("[]") in retrieved
    schema_fail = [r for r in records if not r.get("gate_refused") and not r.get("schema_ok")]

    gated = [r for r in records if r.get("gate_refused")]
    passed = [r for r in refuse if not r.get("gate_refused")]
    return {
        "n_questions": len(records), "n_answerable": len(answerable), "n_should_refuse": len(refuse),
        "prediction_mix_on_answerable": dict(Counter(pred[r["id"]] for r in answerable)),
        "verdicts_given_on_answerable": len(verdict_given),
        "verdicts_correct": sum(pred[r["id"]] == by_id[r["id"]]["gold_eligibility"] for r in verdict_given),
        "informational_predicted_NotApplicable": sum(pred[r["id"]] == "NotApplicable" for r in answerable if by_id[r["id"]]["type"] == "informational"),
        "n_informational": sum(by_id[r["id"]]["type"] == "informational" for r in answerable),
        "false_refusals": {"total": len(refused), "by_gate": len(gate_refused), "by_model": len(refused) - len(gate_refused),
                           "gold_section_in_context": len(in_ctx), "gold_section_ids_wrongly_gated": [r["id"] for r in gate_refused]},
        "answerable_with_gold_in_context": sum(_gold_in_context(r, set(by_id[r["id"]]["gold_section_ids"])) for r in answerable),
        "gate": {"gated": len(gated), "should_refuse_gated": sum(by_id[r["id"]]["type"] == "should_refuse" for r in gated),
                 "should_refuse_passed_gate": [{"id": r["id"], "max_dense_sim": round(r["max_dense_sim"], 3), "model_verdict": pred[r["id"]]} for r in passed]},
        "citations": {"cited_ids": cited, "strict_invented": invented, "strict_invented_rate": invented / cited if cited else None,
                      "invented_that_are_only_bracket_formatting": bracket_only,
                      "invented_after_removing_brackets": invented - bracket_only,
                      "invented_rate_after_removing_brackets": (invented - bracket_only) / cited if cited else None},
        "schema": {"failures": len(schema_fail), "problems": dict(Counter(p.split(":")[0] for r in schema_fail for p in r["schema_problems"])),
                   "degraded_to_fallback": sum(bool(r.get("degraded")) for r in records)},
    }


def to_tables(a: dict) -> list[dict]:
    fr, ci, ga = a["false_refusals"], a["citations"], a["gate"]
    pct = lambda x: "-" if x is None else f"{x:.1%}"
    return [{"title": "Error analysis (why the metrics look the way they do)", "header": ["Finding", "Value"], "rows": [
        ["Verdicts the model uses on answerable questions", ", ".join(f"{k} {v}" for k, v in a["prediction_mix_on_answerable"].items())],
        ["Verdicts given / correct", f"{a['verdicts_given_on_answerable']} / {a['verdicts_correct']}"],
        ["Informational questions answered NotApplicable", f"{a['informational_predicted_NotApplicable']} of {a['n_informational']}"],
        ["False refusals (total / by gate / by model)", f"{fr['total']} / {fr['by_gate']} / {fr['by_model']}"],
        ["False refusals with the gold section in the context", f"{fr['gold_section_in_context']} of {fr['total']}"],
        ["Answerable questions with the gold section in the top-k context", f"{a['answerable_with_gold_in_context']} of {a['n_answerable']}"],
        ["Strict invented-id rate", f"{ci['strict_invented']} of {ci['cited_ids']} = {pct(ci['strict_invented_rate'])}"],
        ["...of which only bracket formatting", str(ci["invented_that_are_only_bracket_formatting"])],
        ["Invented-id rate after removing brackets", f"{ci['invented_after_removing_brackets']} of {ci['cited_ids']} = {pct(ci['invented_rate_after_removing_brackets'])}"],
        ["Schema failures (by rule)", f"{a['schema']['failures']} ({a['schema']['problems']})"],
        ["Answers degraded to the fallback by the schema check", str(a["schema"]["degraded_to_fallback"])],
        ["Unanswerable questions that passed the gate", ", ".join(f"{x['id']} (sim {x['max_dense_sim']}, model said {x['model_verdict']})" for x in ga["should_refuse_passed_gate"]) or "none"],
    ]}]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--name", required=True, help="output stem, e.g. base_test")
    ap.add_argument("--allow-unverified", action="store_true")
    args = ap.parse_args()
    records = [json.loads(x) for x in Path(args.records).read_text(encoding="utf-8").splitlines() if x.strip()]
    a = analyse(records, load_benchmark(args.split, args.allow_unverified))
    out = results_dir("phase2")
    save_json_with_config(out / f"{args.name}_error_analysis.json", a, {"records": args.records, "split": args.split})
    (out / f"{args.name}_error_analysis.md").write_text(to_markdown(to_tables(a)), encoding="utf-8")
    log.info("wrote %s_error_analysis.{json,md}", args.name)


if __name__ == "__main__":
    main()
