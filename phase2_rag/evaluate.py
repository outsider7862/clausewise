"""All Phase 2 / Phase 3 evaluation metrics (the project spec, section 5.6).

Retrieval (no LLM; section level)        Recall@k, MRR across chunking strategy x mode x k
Generation (per system, base or adapter) JSON validity, schema compliance, eligibility accuracy + confusion matrix,
                                         citation precision / recall, invented-id rate, exception recall (judge),
                                         faithfulness (judge), ROUGE-L, refusal correctness, false-refusal rate, latency
Threshold tau                            precision/recall of answer-vs-refuse, swept on the DEV set only
Error analysis                           failure buckets with example ids

Gold labels are at the SECTION level, so a retrieved or cited chunk is mapped to its section(s). By default a chunk counts
through its primary section (`section_id`); `mapping="any"` counts every section the chunk overlaps (more lenient for
fixed-size chunks that straddle boundaries). Unverified benchmark rows are refused unless --allow-unverified is given
(for smoke tests and exploration); final numbers must come from verified rows.

Subcommands:
    python -m phase2_rag.evaluate retrieval --split test           # ablation tables
    python -m phase2_rag.evaluate tau       --split dev            # tau sweep
    python -m phase2_rag.evaluate generate  --split test --tau 0.6 [--adapter PATH] --out results/phase2/base_test.jsonl
    python -m phase2_rag.evaluate score     --records results/phase2/base_test.jsonl [--judge]
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from common.logging import get_logger, save_json_with_config
from common.paths import results_dir
from common.tables import fmt, to_latex, to_markdown
from phase2_rag.schema import ELIGIBILITY

log = get_logger("evaluate")
BENCH = Path(__file__).parent / "benchmark"
LABELS = ELIGIBILITY + ["Invalid"]  # "Invalid" = no usable eligibility value in the model output


# ------------------------------------------------------------------------------------------------ benchmark
def load_benchmark(split: str, allow_unverified: bool = False) -> list[dict]:
    rows = [json.loads(x) for x in (BENCH / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    unverified = [r["id"] for r in rows if not r.get("verified")]
    if unverified and not allow_unverified:
        raise SystemExit(f"{len(unverified)} unverified rows in {split}.jsonl (first: {unverified[:3]}). Verify them in review.csv, "
                         "or pass --allow-unverified for exploration. Final numbers must come from verified rows.")
    return rows


# ------------------------------------------------------------------------------------------------ retrieval
def chunk_sections(chunk, mapping: str) -> set[str]:
    return set(chunk.section_ids) if mapping == "any" else {chunk.section_id}


def retrieval_metrics(retriever, bench: list[dict], mode: str, ks=(1, 3, 5, 8), mapping: str = "primary") -> dict:
    """Recall@k (share of gold sections found in the top k), hit@k (any gold section found) and MRR over answerable questions."""
    answerable = [b for b in bench if b["gold_section_ids"]]
    kmax = max(ks)
    rec = {k: [] for k in ks}
    hit = {k: [] for k in ks}
    rr = []
    for b in answerable:
        gold = set(b["gold_section_ids"])
        hits = retriever.search(b["question"], k=kmax, mode=mode).hits
        secs = [chunk_sections(h.chunk, mapping) for h in hits]
        first = next((i for i, s in enumerate(secs, start=1) if s & gold), None)
        rr.append(1.0 / first if first else 0.0)
        for k in ks:
            found = set().union(*secs[:k]) & gold if secs[:k] else set()
            rec[k].append(len(found) / len(gold))
            hit[k].append(1.0 if found else 0.0)
    mean = lambda v: sum(v) / len(v) if v else 0.0
    return {"n": len(answerable), "mrr": mean(rr), **{f"recall@{k}": mean(rec[k]) for k in ks}, **{f"hit@{k}": mean(hit[k]) for k in ks}}


# ------------------------------------------------------------------------------------------------ tau
def tau_sweep(max_sims: list[float], should_refuse: list[bool], grid: list[float] | None = None) -> list[dict]:
    """For each tau, the gate refuses when max_dense_sim < tau. Positive class = should refuse."""
    grid = grid or [round(0.40 + 0.01 * i, 2) for i in range(0, 46)]
    rows = []
    for tau in grid:
        gated = [s < tau for s in max_sims]
        tp = sum(g and r for g, r in zip(gated, should_refuse))
        fp = sum(g and not r for g, r in zip(gated, should_refuse))
        fn = sum((not g) and r for g, r in zip(gated, should_refuse))
        prec = tp / (tp + fp) if tp + fp else 1.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"tau": tau, "precision": prec, "recall": rec, "f1": f1, "answerable_wrongly_gated": fp,
                     "answerable_total": sum(not r for r in should_refuse)})
    return rows


def pick_tau(sweep: list[dict], max_false_gate: float = 0.0) -> dict:
    """Highest-recall tau whose false-gate rate (answerable questions wrongly refused) is within max_false_gate; ties -> higher precision."""
    ok = [r for r in sweep if r["answerable_total"] and r["answerable_wrongly_gated"] / r["answerable_total"] <= max_false_gate]
    return max(ok or sweep, key=lambda r: (r["recall"], r["precision"], -r["tau"]))


# ------------------------------------------------------------------------------------------------ generation
def predicted_eligibility(rec: dict) -> str:
    """The eligibility the system committed to. Gated -> InsufficientEvidence. Unusable output -> 'Invalid'."""
    if rec.get("gate_refused"):
        return "InsufficientEvidence"
    obj = rec.get("parsed")
    if isinstance(obj, dict) and obj.get("eligibility") in ELIGIBILITY:
        return obj["eligibility"]
    return "Invalid"


def citation_scores(rec: dict, gold_sections: set[str], mapping: str = "primary") -> dict | None:
    """Precision / recall of the cited chunk ids against the gold sections (answerable questions only)."""
    cited = rec.get("cited", [])
    by_id = {r["chunk_id"]: r for r in rec.get("retrieved", [])}
    correct = 0
    found: set[str] = set()
    for cid in cited:
        r = by_id.get(cid)
        if not r:
            continue  # invented id: counts against precision
        secs = set(r["section_ids"]) if mapping == "any" else {r["section_id"]}
        if secs & gold_sections:
            correct += 1
            found |= secs & gold_sections
    return {"precision": correct / len(cited) if cited else 0.0, "recall": len(found) / len(gold_sections), "n_cited": len(cited)}


def generation_metrics(records: list[dict], bench: list[dict], judge: dict | None = None, mapping: str = "primary") -> dict:
    """`records` align with `bench` by id. `judge` optionally maps id -> {"faithfulness": float|None, "exception_recall": float|None}."""
    by_id = {b["id"]: b for b in bench}
    judge = judge or {}
    n = len(records)
    llm = [r for r in records if not r.get("gate_refused")]
    conf = defaultdict(Counter)
    correct = 0
    cit_p, cit_r, invented, cited_total = [], [], 0, 0
    refuse_ok, refuse_n, false_ref, answerable_n = 0, 0, 0, 0
    for r in records:
        g = by_id[r["id"]]
        pred, gold = predicted_eligibility(r), g["gold_eligibility"]
        conf[gold][pred] += 1
        correct += pred == gold
        if g["type"] == "should_refuse":
            refuse_n += 1
            refuse_ok += pred == "InsufficientEvidence"
        else:
            answerable_n += 1
            false_ref += pred == "InsufficientEvidence"
            cs = citation_scores(r, set(g["gold_section_ids"]), mapping)
            if cs and not r.get("gate_refused") and pred != "InsufficientEvidence":  # a refusal cites nothing; it is already a false refusal
                cit_r.append(cs["recall"])
                if cs["n_cited"]:  # precision is undefined when nothing was cited
                    cit_p.append(cs["precision"])
        invented += len(r.get("invented", []))
        cited_total += len(r.get("cited", []))
    mean = lambda v: sum(v) / len(v) if v else None
    out = {
        "n": n, "n_llm_calls": len(llm), "n_gated": n - len(llm),
        "json_validity": mean([float(r["valid_json"]) for r in llm]), "schema_compliance": mean([float(r["schema_ok"]) for r in llm]),
        "eligibility_accuracy": correct / n if n else None,
        "eligibility_accuracy_eligibility_only": mean([float(predicted_eligibility(r) == by_id[r["id"]]["gold_eligibility"]) for r in records if by_id[r["id"]]["type"] == "eligibility"]),
        "confusion_matrix": {g: {p: conf[g][p] for p in LABELS} for g in ELIGIBILITY},
        "citation_precision": mean(cit_p), "citation_recall": mean(cit_r), "invented_id_rate": invented / cited_total if cited_total else None,
        "correct_refusal_rate": refuse_ok / refuse_n if refuse_n else None, "false_refusal_rate": false_ref / answerable_n if answerable_n else None,
        "latency_s_mean": statistics.mean(r["latency_s"] for r in records) if records else None,
        "latency_s_median": statistics.median(r["latency_s"] for r in records) if records else None,
    }
    for key, jk in (("faithfulness", "faithfulness"), ("exception_recall", "exception_recall")):
        vals = [j[jk] for j in judge.values() if j.get(jk) is not None]
        out[key] = mean(vals)
        out[f"n_{key}_scored"] = len(vals) if judge else None  # how many questions the judge actually covered
    return out


def error_buckets(records: list[dict], bench: list[dict], judge: dict | None = None) -> dict[str, list[str]]:
    """Failure buckets with example ids, so concrete cases can be picked for the report and the video."""
    by_id = {b["id"]: b for b in bench}
    judge = judge or {}
    buckets: dict[str, list[str]] = defaultdict(list)
    for r in records:
        g = by_id[r["id"]]
        pred = predicted_eligibility(r)
        if g["type"] != "should_refuse" and pred not in (g["gold_eligibility"], "InsufficientEvidence"):
            buckets["wrong_eligibility"].append(r["id"])  # answered, but with the wrong verdict (refusals and unanswerable misses have their own buckets)
        if g["type"] != "should_refuse" and pred == "InsufficientEvidence":
            buckets["false_refusal"].append(r["id"])
        if g["type"] == "should_refuse" and pred != "InsufficientEvidence":
            buckets["answered_unanswerable"].append(r["id"])
        er = judge.get(r["id"], {}).get("exception_recall")
        if er is not None and er < 1.0:  # 0.0 (every gold exception missed) must count, so no `or` default here
            buckets["missed_exception"].append(r["id"])
        if r.get("invented"):
            buckets["invented_citation"].append(r["id"])
        if not r.get("gate_refused") and not r.get("schema_ok"):
            buckets["parse_or_schema_failure"].append(r["id"])
        trap = g.get("trap_section_id")
        if trap and any(c["section_id"] == trap for c in r.get("retrieved", []) if c["chunk_id"] in r.get("cited", [])):
            buckets["cross_document_conflation"].append(r["id"])
    return dict(buckets)


# ------------------------------------------------------------------------------------------------ judge (LLM-as-judge)
def run_judge(records: list[dict], bench: list[dict], retriever, judge_client) -> dict:
    """Faithfulness (claims supported by the provided context) and exception recall, scored by the judge model."""
    from common.llm_client import QuotaExhausted
    from phase2_rag.prompts import EXCEPTION_JUDGE, FAITHFULNESS_JUDGE, JUDGE_SYSTEM

    by_id = {b["id"]: b for b in bench}
    chunks = {c.chunk_id: c for c in retriever.chunks}
    out = {}
    for r in records:
        g = by_id[r["id"]]
        res = {"faithfulness": None, "exception_recall": None}
        obj = r.get("parsed")
        if r.get("gate_refused") or not isinstance(obj, dict) or g["type"] == "should_refuse":
            out[r["id"]] = res
            continue
        context = "\n\n".join(f"[{c['chunk_id']}]\n{chunks[c['chunk_id']].text}" for c in r["retrieved"] if c["chunk_id"] in chunks)
        text = " ".join([str(obj.get("answer", ""))] + [str(x) for x in obj.get("conditions", [])] + [str(x) for x in obj.get("exceptions", [])])
        try:
            claims = json.loads(judge_client.complete(FAITHFULNESS_JUDGE.format(context=context, answer=text), JUDGE_SYSTEM, json_mode=True).text)["claims"]
            if claims:
                res["faithfulness"] = sum(bool(c.get("supported")) for c in claims) / len(claims)
            if g["gold_exceptions"]:
                gold = "\n".join(f"{i + 1}. {e}" for i, e in enumerate(g["gold_exceptions"]))
                cov = json.loads(judge_client.complete(EXCEPTION_JUDGE.format(gold=gold, system=text), JUDGE_SYSTEM, json_mode=True).text)["covered"]
                if len(cov) == len(g["gold_exceptions"]):
                    res["exception_recall"] = sum(bool(x) for x in cov) / len(cov)
        except QuotaExhausted:
            raise  # a real daily-quota stop must not be silently skipped
        except (ValueError, KeyError, TypeError, RuntimeError):
            pass  # an unparseable reply, or a call that kept failing after retries, leaves that metric empty for this question; the count of scored items is reported
        out[r["id"]] = res
    return out


def text_similarity(records: list[dict], bench: list[dict], bertscore: bool = False) -> dict:
    """ROUGE-L (and optionally BERTScore) of the answer text against gold_answer, over answerable questions the model answered."""
    by_id = {b["id"]: b for b in bench}
    pairs = [(str(r["parsed"].get("answer", "")), by_id[r["id"]]["gold_answer"]) for r in records
             if isinstance(r.get("parsed"), dict) and by_id[r["id"]]["type"] != "should_refuse" and not r.get("gate_refused")]
    if not pairs:
        return {"rouge_l": None, "bertscore_f1": None, "n": 0}
    from rouge_score import rouge_scorer

    sc = rouge_scorer.RougeScorer(["rougeL"])
    out = {"rouge_l": sum(sc.score(ref, hyp)["rougeL"].fmeasure for hyp, ref in pairs) / len(pairs), "bertscore_f1": None, "n": len(pairs)}
    if bertscore:
        from bert_score import score as bscore

        _, _, f = bscore([p[0] for p in pairs], [p[1] for p in pairs], lang="en", verbose=False)
        out["bertscore_f1"] = float(f.mean())
    return out


# ------------------------------------------------------------------------------------------------ tables
def retrieval_tables(results: list[dict]) -> list[dict]:
    """results: [{"strategy","mode","metrics":{...}}] -> one table per mapping is up to the caller; here one table."""
    ks = sorted({int(k.split("@")[1]) for r in results for k in r["metrics"] if k.startswith("recall@")})
    header = ["Chunking", "Mode", "MRR"] + [f"R@{k}" for k in ks]
    rows = [[r["strategy"], r["mode"], fmt(r["metrics"]["mrr"])] + [fmt(r["metrics"][f"recall@{k}"]) for k in ks] for r in results]
    return [{"title": "Retrieval ablation (section-level Recall@k and MRR)", "header": header, "rows": rows}]


def generation_table(name_to_metrics: dict[str, dict]) -> dict:
    names = list(name_to_metrics)
    spec = [("JSON validity", "json_validity"), ("Schema compliance", "schema_compliance"), ("Eligibility accuracy", "eligibility_accuracy"),
            ("Citation precision", "citation_precision"), ("Citation recall", "citation_recall"), ("Invented-id rate", "invented_id_rate"),
            ("Exception recall (judge)", "exception_recall"), ("Faithfulness (judge)", "faithfulness"), ("Correct-refusal rate", "correct_refusal_rate"),
            ("False-refusal rate", "false_refusal_rate"), ("Mean latency (s)", "latency_s_mean")]
    return {"title": "Generation metrics", "header": ["Metric"] + names, "rows": [[label] + [fmt(name_to_metrics[n].get(key)) for n in names] for label, key in spec]}


# ------------------------------------------------------------------------------------------------ CLI
def _load_retriever(strategy: str, args):
    from phase2_rag.index import HashEmbedder
    from phase2_rag.retrieve import Retriever

    return Retriever.load(strategy, embedder=HashEmbedder(), smoke=True) if args.smoke else Retriever.load(strategy)


def _cmd_retrieval(args) -> None:
    from phase2_rag.chunk import load_config
    from phase2_rag.retrieve import MODES

    bench = load_benchmark(args.split, args.allow_unverified or args.smoke)
    cfg = load_config()
    results = []
    for strategy in cfg["chunking"]:
        retriever = _load_retriever(strategy, args)
        for mode in MODES:
            m = retrieval_metrics(retriever, bench, mode, mapping=args.mapping)
            results.append({"strategy": strategy, "mode": mode, "metrics": m})
            log.info("%-10s %-7s n=%d MRR=%.3f R@1=%.3f R@4~R@5=%.3f R@8=%.3f", strategy, mode, m["n"], m["mrr"], m["recall@1"], m["recall@5"], m["recall@8"])
    out = results_dir("phase2") if not args.smoke else _smoke_dir()
    tables = retrieval_tables(results)
    save_json_with_config(out / f"retrieval_ablation_{args.split}.json", {"rows": results}, {"split": args.split, "mapping": args.mapping, "unverified_allowed": args.allow_unverified})
    (out / f"retrieval_ablation_{args.split}.md").write_text(to_markdown(tables), encoding="utf-8")
    (out / f"retrieval_ablation_{args.split}.tex").write_text(to_latex(tables), encoding="utf-8")


def _cmd_tau(args) -> None:
    bench = load_benchmark(args.split, args.allow_unverified or args.smoke)
    retriever = _load_retriever(args.strategy, args)
    sims = [retriever.search(b["question"], k=1, mode="dense").max_dense_sim for b in bench]
    refuse = [b["type"] == "should_refuse" for b in bench]
    sweep = tau_sweep(sims, refuse)
    best = pick_tau(sweep, args.max_false_gate)
    out = results_dir("phase2") if not args.smoke else _smoke_dir()
    save_json_with_config(out / f"tau_sweep_{args.split}.json", {"sweep": sweep, "chosen": best, "max_sims": dict(zip([b["id"] for b in bench], sims))},
                          {"split": args.split, "strategy": args.strategy, "max_false_gate": args.max_false_gate, "unverified_allowed": args.allow_unverified})
    from common.plotting import plot_loss_curves  # noqa: F401  (style helper import keeps matplotlib config consistent)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r["tau"] for r in sweep], [r["precision"] for r in sweep], label="refusal precision")
    ax.plot([r["tau"] for r in sweep], [r["recall"] for r in sweep], label="refusal recall")
    ax.axvline(best["tau"], color="gray", ls="--", label=f"chosen tau={best['tau']}")
    ax.set_xlabel("tau (min cosine similarity to answer)"); ax.set_ylabel("score"); ax.grid(alpha=0.3); ax.legend(); fig.tight_layout()
    fig.savefig(out / f"tau_sweep_{args.split}.png", dpi=200)
    log.info("chosen tau=%.2f (precision %.2f, recall %.2f, answerable wrongly gated %d/%d)", best["tau"], best["precision"], best["recall"],
             best["answerable_wrongly_gated"], best["answerable_total"])


def _cmd_generate(args) -> None:
    from phase2_rag.chunk import load_config
    from phase2_rag.generate import Generator, StubGenerator, answer_question

    cfg = load_config()
    bench = load_benchmark(args.split, args.allow_unverified or args.smoke)
    retriever = _load_retriever(args.strategy or cfg["default_chunking"], args)
    gen = StubGenerator() if args.smoke else Generator(cfg["generation"]["model_id"], args.adapter, max_new_tokens=cfg["generation"]["max_new_tokens"])
    tau = args.tau if args.tau is not None else (None if str(cfg["guardrail"]["tau"]) == "TBD" else float(cfg["guardrail"]["tau"]))
    records = []
    for b in bench:
        rec = answer_question(b["question"], retriever, gen, k=args.k or cfg["retrieval"]["k"], mode=args.mode or cfg["retrieval"]["mode"], tau=tau)
        rec["id"] = b["id"]
        records.append(rec)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    log.info("wrote %d records -> %s (tau=%s, adapter=%s)", len(records), out, tau, args.adapter)


def _cmd_score(args) -> None:
    from common.llm_client import LLMClient

    records = [json.loads(x) for x in Path(args.records).read_text(encoding="utf-8").splitlines() if x.strip()]
    bench = load_benchmark(args.split, args.allow_unverified or args.smoke)
    judge = None
    judge_model = None
    if args.judge:
        jc = LLMClient("judge", model=args.judge_model)
        judge, judge_model = run_judge(records, bench, _load_retriever(args.strategy or "structure", args), jc), jc.model
    metrics = generation_metrics(records, bench, judge)
    metrics["text_similarity"] = text_similarity(records, bench, args.bertscore)
    buckets = error_buckets(records, bench, judge)
    out = results_dir("phase2") if not args.smoke else _smoke_dir()
    stem = Path(args.records).stem
    save_json_with_config(out / f"{stem}_metrics.json", {"metrics": metrics, "error_buckets": buckets, "judge_per_question": judge},
                          {"records": str(args.records), "judge_model": judge_model, "unverified_allowed": args.allow_unverified})
    log.info("%s", json.dumps({k: v for k, v in metrics.items() if k not in ("confusion_matrix",)}, indent=1))
    log.info("error buckets: %s", {k: len(v) for k, v in buckets.items()})


def _smoke_dir() -> Path:
    from common.paths import subdir

    return subdir("smoke", "phase2_results")  # smoke output never goes to results/


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("retrieval", "tau", "generate", "score"):
        p = sub.add_parser(name)
        p.add_argument("--split", default="test")
        p.add_argument("--allow-unverified", action="store_true")
        p.add_argument("--smoke", action="store_true", help="hashing embedder + stub generator on the smoke index; output goes to DATA_ROOT/smoke, never results/")
        p.add_argument("--strategy", default=None)
        p.add_argument("--mapping", default="primary", choices=["primary", "any"])
        if name == "tau":
            p.set_defaults(split="dev", strategy="structure")
            p.add_argument("--max-false-gate", type=float, default=0.0, help="largest share of answerable questions the gate may wrongly refuse")
        if name == "generate":
            p.add_argument("--tau", type=float, default=None); p.add_argument("--adapter", default=None); p.add_argument("--out", required=True)
            p.add_argument("--k", type=int, default=None); p.add_argument("--mode", default=None)
        if name == "score":
            p.add_argument("--records", required=True); p.add_argument("--judge", action="store_true"); p.add_argument("--bertscore", action="store_true")
            p.add_argument("--judge-model", default=None, help="override the judge model id (e.g. one with free-tier quota left)")
    args = ap.parse_args()
    {"retrieval": _cmd_retrieval, "tau": _cmd_tau, "generate": _cmd_generate, "score": _cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
