"""Ablation: Base + RAG versus LoRA + RAG on the same benchmark, under identical conditions.

One model object is loaded with the adapter; the base condition runs through the same weights with the adapter switched
off (`with generator.base_only()`), so nothing but the adapter differs:

    retrieval   computed once per question and cached in results/retrieval_cache.jsonl (chunk ids and scores only), then
                reused by both conditions, so both see the same excerpts in the same order
    prompt      phase2_rag/prompts.py, shared with the training data
    decoding    greedy, the same max_new_tokens, no repair retries
    gate        the same tau (the retrieval-level refusal runs before the model, so it is identical by construction)

Outputs in results/phase3/: <run>_{base,peft}_<split>.jsonl (every per-question record), the same metrics tables as Phase 2
(ablation_<split>.{json,md,tex}), a per-question comparison CSV, a paired-bootstrap interval for the accuracy and schema
differences (with 45 questions a difference needs an interval to mean anything), and the error analysis of both conditions.

Run:  python -m phase3_peft.ablation --adapter PATH [--split test] [--judge] [--judge-model ID] [--smoke]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from common.logging import get_logger, save_json_with_config
from common.paths import REPO_ROOT, results_dir, subdir
from common.tables import to_latex, to_markdown
from phase2_rag.chunk import load_config
from phase2_rag.error_analysis import analyse, to_tables
from phase2_rag.evaluate import (error_buckets, generation_metrics, generation_table, load_benchmark, predicted_eligibility, run_judge,
                                 text_similarity)
from phase2_rag.generate import Generator, StubGenerator, answer_question
from phase2_rag.retrieve import Hit, Retrieval

log = get_logger("ablation")
CACHE = REPO_ROOT / "results" / "retrieval_cache.jsonl"


# ------------------------------------------------------------------------------------------------ retrieval cache
def cache_key(split: str, qid: str, strategy: str, mode: str, k: int) -> str:
    return f"{split}|{qid}|{strategy}|{mode}|{k}"


def load_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return {r["key"]: r for r in rows}


def retrieve_cached(retriever, bench: list[dict], split: str, strategy: str, mode: str, k: int, path: Path = CACHE) -> dict[str, Retrieval]:
    """Retrieval for every question. Read from the cache when present, computed and appended otherwise."""
    cache = load_cache(path)
    by_chunk = {c.chunk_id: c for c in retriever.chunks}
    out: dict[str, Retrieval] = {}
    new_rows = []
    for b in bench:
        key = cache_key(split, b["id"], strategy, mode, k)
        row = cache.get(key)
        if row is None or any(h["chunk_id"] not in by_chunk for h in row["hits"]):  # a changed index invalidates the entry
            ret = retriever.search(b["question"], k=k, mode=mode)
            row = {"key": key, "question": b["question"], "max_dense_sim": ret.max_dense_sim,
                   "hits": [{"chunk_id": h.chunk.chunk_id, "rank": h.rank, "score": h.score, "dense_sim": h.dense_sim} for h in ret.hits]}
            new_rows.append(row)
        out[b["id"]] = Retrieval(b["question"], mode, [Hit(by_chunk[h["chunk_id"]], h["rank"], h["score"], h["dense_sim"]) for h in row["hits"]], row["max_dense_sim"])
    if new_rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in new_rows)
        log.info("retrieval cache: %d computed, %d reused (%s)", len(new_rows), len(bench) - len(new_rows), path)
    return out


# ------------------------------------------------------------------------------------------------ statistics
def paired_bootstrap(a: list[float], b: list[float], n: int = 10000, seed: int = 0) -> dict:
    """Mean of (b - a) over paired questions with a 95% percentile bootstrap interval."""
    rng = random.Random(seed)
    diffs = [y - x for x, y in zip(a, b)]
    m = len(diffs)
    means = sorted(sum(diffs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return {"mean_diff": sum(diffs) / m, "ci95": [means[int(0.025 * n)], means[int(0.975 * n) - 1]], "n": m}


# ------------------------------------------------------------------------------------------------ run
def run_condition(name: str, gen, retriever, bench: list[dict], rets: dict[str, Retrieval], k: int, mode: str, tau: float | None) -> list[dict]:
    records = []
    for b in bench:
        if name == "base":
            with gen.base_only():
                rec = answer_question(b["question"], retriever, gen, k=k, mode=mode, tau=tau, retrieval=rets[b["id"]])
            rec["adapter"] = None
        else:
            rec = answer_question(b["question"], retriever, gen, k=k, mode=mode, tau=tau, retrieval=rets[b["id"]])
        rec["id"], rec["condition"] = b["id"], name
        records.append(rec)
    return records


def per_question_csv(path: Path, bench: list[dict], recs: dict[str, list[dict]]) -> None:
    by = {c: {r["id"]: r for r in rs} for c, rs in recs.items()}
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "type", "gold_eligibility", "question", "base_pred", "peft_pred", "base_schema_ok", "peft_schema_ok", "base_cited", "peft_cited"])
        for b in bench:
            r0, r1 = by["base"][b["id"]], by["peft"][b["id"]]
            w.writerow([b["id"], b["type"], b["gold_eligibility"], b["question"], predicted_eligibility(r0), predicted_eligibility(r1),
                        r0["schema_ok"], r1["schema_ok"], ";".join(r0["cited"]), ";".join(r1["cited"])])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None, help="path to the trained adapter (required unless --smoke)")
    ap.add_argument("--run-name", default="peft")
    ap.add_argument("--split", default="test")
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--allow-unverified", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="stub generator and hashing embedder on the smoke index; output goes to DATA_ROOT/smoke, never results/")
    args = ap.parse_args()
    if not args.adapter and not args.smoke:
        raise SystemExit("--adapter is required")

    cfg = load_config()
    k, mode, strategy = cfg["retrieval"]["k"], cfg["retrieval"]["mode"], cfg["default_chunking"]
    tau = args.tau if args.tau is not None else float(cfg["guardrail"]["tau"])
    bench = load_benchmark(args.split, args.allow_unverified or args.smoke)

    from phase2_rag.index import HashEmbedder
    from phase2_rag.retrieve import Retriever

    retriever = Retriever.load(strategy, embedder=HashEmbedder(), smoke=True) if args.smoke else Retriever.load(strategy)
    out = subdir("smoke", "phase3", "results") if args.smoke else results_dir("phase3")
    rets = retrieve_cached(retriever, bench, args.split, strategy, mode, k, (out / "retrieval_cache.jsonl") if args.smoke else CACHE)
    gen = StubGenerator() if args.smoke else Generator(cfg["generation"]["model_id"], args.adapter, max_new_tokens=cfg["generation"]["max_new_tokens"])

    records = {c: run_condition(c, gen, retriever, bench, rets, k, mode, tau) for c in ("base", "peft")}
    judges, judge_model = {}, None
    if args.judge:
        from common.llm_client import LLMClient

        jc = LLMClient("judge", model=args.judge_model)
        judge_model = jc.model
        judges = {c: run_judge(records[c], bench, retriever, jc) for c in records}
    metrics = {}
    for c, rs in records.items():
        m = generation_metrics(rs, bench, judges.get(c))
        m["text_similarity"] = text_similarity(rs, bench) if not args.smoke else {}
        metrics[c] = m
        (out / f"{args.run_name}_{c}_{args.split}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rs) + "\n", encoding="utf-8")
        save_json_with_config(out / f"{args.run_name}_{c}_{args.split}_metrics.json", {"metrics": m, "error_buckets": error_buckets(rs, bench, judges.get(c)),
                              "judge_per_question": judges.get(c)}, {"adapter": args.adapter if c == "peft" else None, "tau": tau, "k": k, "mode": mode,
                              "strategy": strategy, "judge_model": judge_model})
        (out / f"{args.run_name}_{c}_{args.split}_error_analysis.md").write_text(to_markdown(to_tables(analyse(rs, bench))), encoding="utf-8")

    by = {c: {r["id"]: r for r in rs} for c, rs in records.items()}
    correct = {c: [float(predicted_eligibility(by[c][b["id"]]) == b["gold_eligibility"]) for b in bench] for c in records}
    schema = {c: [float(bool(by[c][b["id"]]["schema_ok"]) or bool(by[c][b["id"]]["gate_refused"])) for b in bench] for c in records}
    boot = {"eligibility_correct": paired_bootstrap(correct["base"], correct["peft"]), "schema_ok_or_gated": paired_bootstrap(schema["base"], schema["peft"])}
    table = generation_table({"Base + RAG": metrics["base"], "LoRA + RAG": metrics["peft"]})
    tag = f"ablation_{args.run_name}_{args.split}"
    save_json_with_config(out / f"{tag}.json", {"metrics": metrics, "paired_bootstrap": boot},
                          {"adapter": args.adapter, "split": args.split, "tau": tau, "k": k, "mode": mode, "strategy": strategy, "judge_model": judge_model,
                           "max_new_tokens": cfg["generation"]["max_new_tokens"], "unverified_allowed": args.allow_unverified})
    (out / f"{tag}.md").write_text(to_markdown([table]), encoding="utf-8")
    (out / f"{tag}.tex").write_text(to_latex([table]), encoding="utf-8")
    per_question_csv(out / f"{tag}_per_question.csv", bench, records)
    log.info("eligibility accuracy base %.3f -> LoRA %.3f; schema compliance %.3f -> %.3f", metrics["base"]["eligibility_accuracy"], metrics["peft"]["eligibility_accuracy"],
             metrics["base"]["schema_compliance"] or 0, metrics["peft"]["schema_compliance"] or 0)
    log.info("paired bootstrap (peft - base): %s", json.dumps(boot))


if __name__ == "__main__":
    main()
