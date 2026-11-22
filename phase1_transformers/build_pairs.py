"""Build clause -> plain-English pairs -> DATA_ROOT/phase1/pairs.jsonl

Two sources, kept distinguishable by the `source` field:
  plain_english  human-written summaries from Manor & Li (2019), "Plain English Summarization of
                 Contracts" (Hub: joelniklaus/plain_english_contracts_summarization). Small.
  synthetic      teacher-LLM simplifications of clauses from the pool. THESE ARE SYNTHETIC and are
                 described as such in the README.

Synthetic pairs are validated before use:
  * target/source word-length ratio within [0.3, 1.2]
  * non-copying: ROUGE-L F1 between target and source below 0.85
  * target is non-empty, single paragraph, contains no list markers or "here is" boilerplate
Drop counts per reason are written to results/phase1/pairs_report.json.

Run:  python -m phase1_transformers.build_pairs [--n-synthetic 4000] [--smoke]
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter

import requests

from common.llm_client import LLMClient, QuotaExhausted
from common.logging import get_logger, save_json_with_config
from common.paths import results_dir, subdir
from phase1_transformers.data import load_jsonl, save_jsonl
from phase1_transformers.metrics import rouge_l_f1

log = get_logger("build_pairs")
PE_URL = "https://huggingface.co/datasets/joelniklaus/plain_english_contracts_summarization/resolve/main/all_v1.json"
BATCH = 8
SYSTEM = "You rewrite legal clauses in plain English. Reply with JSON only."


def build_prompt(batch: list[dict]) -> str:
    items = "\n".join(f"{i + 1}. {r['text']}" for i, r in enumerate(batch))
    return (
        "Rewrite each numbered clause from a consumer policy in plain English for a non-lawyer. Keep every "
        "condition, number, deadline and exception. Do not add anything that is not in the clause. Use one or "
        "two short sentences. Do not copy the clause wording where a simpler word exists.\n\n"
        f"Clauses:\n{items}\n\n"
        'Return JSON: {"simplified": [{"i": 1, "text": "..."}, ...]} '
        f"with exactly {len(batch)} entries."
    )


def validate(src: str, tgt: str) -> str | None:
    """Return a drop reason, or None if the pair is acceptable."""
    if not tgt.strip():
        return "empty"
    if re.match(r"(?i)\s*(here is|here's|sure)", tgt) or re.search(r"^\s*[-*\d]+[.)]\s", tgt):
        return "boilerplate_or_list"
    ratio = len(tgt.split()) / max(len(src.split()), 1)
    if not 0.3 <= ratio <= 1.2:
        return "length_ratio"
    if rouge_l_f1(tgt, src) >= 0.85:
        return "copies_source"
    return None


def plain_english_pairs() -> list[dict]:
    data = requests.get(PE_URL, timeout=180).json()
    rows = []
    for k, v in data.items():
        src, tgt = " ".join(v["original_text"].split()), " ".join(v["reference_summary"].split())
        if len(src.split()) >= 8 and len(tgt.split()) >= 5:
            rows.append({"id": f"pe-{k}", "doc_id": f"pe-{v.get('doc', k)}", "src": src, "tgt": tgt, "source": "plain_english"})
    log.info("plain_english: %d usable pairs", len(rows))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-synthetic", type=int, default=4000)
    ap.add_argument("--model", default=None, help="override the teacher model ID (e.g. a second Groq model with its own quota)")
    ap.add_argument("--role", default="teacher", choices=["teacher", "judge"],
                    help="which configured LLM to use; 'judge' = Gemini, a separate free quota (Phase 1 data is not judged, so this is safe)")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        from phase1_transformers.data import synthetic_clauses
        pool = [dict(r, lm_only=False) for r in synthetic_clauses(16)]
        teacher, pe, rep_dir, out = None, [], subdir("smoke", "pairs"), subdir("smoke", "pairs") / "pairs.jsonl"
    else:
        pool = [r for r in load_jsonl(subdir("phase1") / "clauses.jsonl") if not r["lm_only"]]
        teacher, pe, rep_dir, out = LLMClient(args.role, model=args.model), plain_english_pairs(), results_dir("phase1"), subdir("phase1") / "pairs.jsonl"

    rng = random.Random(0)
    rng.shuffle(pool)
    pool = [r for r in pool if 12 <= len(r["text"].split()) <= 80][: args.n_synthetic]

    kept, drops, failed = [], Counter(), 0
    for i in range(0, len(pool), BATCH):
        batch = pool[i : i + BATCH]
        if teacher is None:  # smoke: fake teacher output
            outs = {j + 1: "In short, " + " ".join(r["text"].split()[: len(r["text"].split()) // 2]) for j, r in enumerate(batch)}
        else:
            try:
                resp = teacher.complete(build_prompt(batch), SYSTEM, json_mode=True, temperature=0.3)
            except QuotaExhausted as e:
                log.warning("daily quota reached after %d/%d clauses; saving what we have (%s)", i, len(pool), str(e)[:120])
                break
            try:
                outs = {int(d["i"]): str(d["text"]) for d in json.loads(resp.text)["simplified"]}
            except (ValueError, KeyError, TypeError):
                failed += 1
                continue
        for j, r in enumerate(batch):
            tgt = " ".join(outs.get(j + 1, "").split())
            reason = validate(r["text"], tgt)
            if reason:
                drops[reason] += 1
            else:
                kept.append({"id": f"syn-{r['id']}", "doc_id": r["doc_id"], "src": r["text"], "tgt": tgt, "source": "synthetic"})
        if (i // BATCH) % 25 == 0:
            log.info("processed %d/%d clauses, kept %d", min(i + BATCH, len(pool)), len(pool), len(kept))

    rows = pe + kept
    save_jsonl(out, rows)
    report = {
        "teacher_model": getattr(teacher, "model", "stub"),
        "teacher_provider": getattr(teacher, "provider", "stub"),
        "plain_english_pairs": len(pe),
        "synthetic_kept": len(kept),
        "synthetic_dropped": dict(drops),
        "failed_batches": failed,
    }
    save_json_with_config(rep_dir / "pairs_report.json", report, {"batch": BATCH, "n_synthetic": args.n_synthetic, "smoke": args.smoke})
    log.info("wrote %d pairs -> %s | %s", len(rows), out, report)


if __name__ == "__main__":
    main()
