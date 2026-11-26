import json

import pytest

from phase2_rag.chunk import Chunk
from phase2_rag.evaluate import (
    citation_scores, error_buckets, generation_metrics, load_benchmark, pick_tau, predicted_eligibility, retrieval_metrics, tau_sweep,
)
from phase2_rag.index import HashEmbedder, bm25_tokens
from phase2_rag.retrieve import Retriever


def _chunk(cid, sid, text, sids=None):
    return Chunk(cid, "acme", "Acme", "returns", sid, sids or [sid], "Path", 1, 0, len(text), len(text.split()), text)


def _retriever():
    chunks = [_chunk("acme_Chunk1", "acme/1", "Items may be returned within 30 days of delivery for a refund."),
              _chunk("acme_Chunk2", "acme/2", "We share browsing history with advertising partners."),
              _chunk("acme_Chunk3", "acme/3", "Warranty covers manufacturing defects for one year."),
              _chunk("acme_Chunk4", "acme/4", "Gift cards cannot be returned.", ["acme/4", "acme/1"])]
    emb = HashEmbedder()
    return Retriever(chunks, emb.encode([c.embed_text() for c in chunks]), [bm25_tokens(c.embed_text()) for c in chunks], emb, candidates=10)


BENCH = [
    {"id": "t-1", "question": "can I return an item for a refund within 30 days", "type": "eligibility", "gold_eligibility": "Yes",
     "gold_section_ids": ["acme/1"], "gold_exceptions": ["gift cards"], "gold_answer": "Yes, within 30 days."},
    {"id": "t-2", "question": "do you share my browsing history with advertisers", "type": "informational", "gold_eligibility": "NotApplicable",
     "gold_section_ids": ["acme/2"], "gold_exceptions": [], "gold_answer": "Yes with partners."},
    {"id": "t-3", "question": "what is the capital of australia", "type": "should_refuse", "gold_eligibility": "InsufficientEvidence",
     "gold_section_ids": [], "gold_exceptions": [], "gold_answer": "Insufficient evidence."},
]


# ------------------------------------------------------------------------------------------------ benchmark guard
def test_unverified_benchmark_rows_are_refused_unless_explicitly_allowed(tmp_path, monkeypatch):
    import phase2_rag.evaluate as ev

    monkeypatch.setattr(ev, "BENCH", tmp_path)
    (tmp_path / "x.jsonl").write_text(json.dumps({"id": "a", "verified": False}) + "\n" + json.dumps({"id": "b", "verified": True}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        load_benchmark("x")
    assert len(load_benchmark("x", allow_unverified=True)) == 2


# ------------------------------------------------------------------------------------------------ retrieval metrics
def test_retrieval_metrics_primary_vs_any_mapping_and_mrr():
    ret = _retriever()
    bench = [dict(BENCH[0], gold_section_ids=["acme/1"], question="gift cards cannot be returned")]
    primary = retrieval_metrics(ret, bench, "dense", ks=(1, 4), mapping="primary")
    anym = retrieval_metrics(ret, bench, "dense", ks=(1, 4), mapping="any")
    # the gift-card chunk is primary acme/4 but also overlaps acme/1: counted only by the lenient mapping at rank 1
    assert anym["recall@1"] == 1.0 and primary["recall@1"] == 0.0
    assert primary["recall@4"] == 1.0 and 0 < primary["mrr"] < 1.0 and anym["mrr"] == 1.0
    assert retrieval_metrics(ret, [BENCH[2]], "dense")["n"] == 0  # refusal questions have no gold section and are skipped


# ------------------------------------------------------------------------------------------------ tau
def test_tau_sweep_trades_refusal_recall_against_wrongly_gated_answerable_questions():
    sims = [0.80, 0.75, 0.62, 0.55, 0.50]  # first three answerable, last two should be refused
    refuse = [False, False, False, True, True]
    sweep = tau_sweep(sims, refuse, grid=[0.45, 0.52, 0.60, 0.70, 0.90])
    by_tau = {r["tau"]: r for r in sweep}
    assert by_tau[0.45]["recall"] == 0.0 and by_tau[0.60]["recall"] == 1.0 and by_tau[0.60]["answerable_wrongly_gated"] == 0
    assert by_tau[0.90]["answerable_wrongly_gated"] == 3 and by_tau[0.90]["precision"] == pytest.approx(0.4)
    assert pick_tau(sweep)["tau"] == 0.60  # best recall that does not refuse any answerable question
    assert pick_tau(sweep, max_false_gate=1.0)["tau"] in (0.70, 0.90, 0.60)  # allowing false refusals cannot lower recall


# ------------------------------------------------------------------------------------------------ generation metrics
def _rec(i, parsed, cited=(), invented=(), retrieved=(), gate=False, valid=True, schema=True, latency=1.0):
    return {"id": i, "gate_refused": gate, "parsed": parsed, "valid_json": valid, "schema_ok": schema, "cited": list(cited), "invented": list(invented),
            "retrieved": [{"chunk_id": c, "section_id": s, "section_ids": [s]} for c, s in retrieved], "latency_s": latency}


def test_predicted_eligibility_covers_gated_valid_and_invalid_outputs():
    assert predicted_eligibility(_rec("x", None, gate=True)) == "InsufficientEvidence"
    assert predicted_eligibility(_rec("x", {"eligibility": "Yes"})) == "Yes"
    assert predicted_eligibility(_rec("x", {"eligibility": "Maybe"})) == "Invalid" and predicted_eligibility(_rec("x", None)) == "Invalid"


def test_citation_scores_count_invented_ids_against_precision():
    r = _rec("t-1", {}, cited=["acme_Chunk1", "acme_Chunk9"], invented=["acme_Chunk9"], retrieved=[("acme_Chunk1", "acme/1"), ("acme_Chunk2", "acme/2")])
    s = citation_scores(r, {"acme/1"})
    assert s["precision"] == 0.5 and s["recall"] == 1.0 and s["n_cited"] == 2


def test_generation_metrics_end_to_end_on_a_small_hand_checked_set():
    records = [
        _rec("t-1", {"eligibility": "Yes"}, cited=["acme_Chunk1"], retrieved=[("acme_Chunk1", "acme/1")]),
        _rec("t-2", {"eligibility": "InsufficientEvidence"}, cited=[], retrieved=[("acme_Chunk2", "acme/2")]),  # false refusal
        _rec("t-3", None, gate=True, valid=False, schema=False),  # correctly gated
    ]
    m = generation_metrics(records, BENCH)
    assert m["n"] == 3 and m["n_llm_calls"] == 2 and m["n_gated"] == 1
    assert m["json_validity"] == 1.0 and m["schema_compliance"] == 1.0  # gated item excluded: no LLM output to judge
    assert m["eligibility_accuracy"] == pytest.approx(2 / 3) and m["correct_refusal_rate"] == 1.0 and m["false_refusal_rate"] == 0.5
    assert m["citation_precision"] == 1.0 and m["invented_id_rate"] == 0.0
    assert m["confusion_matrix"]["NotApplicable"]["InsufficientEvidence"] == 1


def test_error_buckets_name_each_failure_with_example_ids():
    bench = BENCH + [dict(BENCH[0], id="t-4", trap_section_id="acme/9", gold_eligibility="No")]
    records = [
        _rec("t-1", {"eligibility": "No"}, cited=["acme_Chunk1"], invented=["acme_Chunk8"], retrieved=[("acme_Chunk1", "acme/1")]),  # wrong + invented
        _rec("t-2", {"eligibility": "InsufficientEvidence"}),  # false refusal
        _rec("t-3", {"eligibility": "Yes"}),  # answered an unanswerable question
        _rec("t-4", None, valid=False, schema=False, cited=["acme_Chunk9"], retrieved=[("acme_Chunk9", "acme/9")]),  # parse failure + conflation
    ]
    b = error_buckets(records, bench, judge={"t-1": {"exception_recall": 0.0}})
    assert b["wrong_eligibility"] == ["t-1", "t-4"] and b["false_refusal"] == ["t-2"] and b["answered_unanswerable"] == ["t-3"]
    assert b["invented_citation"] == ["t-1"] and b["missed_exception"] == ["t-1"] and b["parse_or_schema_failure"] == ["t-4"]
    assert b["cross_document_conflation"] == ["t-4"]


def test_error_analysis_separates_bracket_formatting_from_real_invented_ids_and_gate_from_model_refusals():
    from phase2_rag.error_analysis import analyse

    ret = [{"chunk_id": "acme_Chunk1", "section_id": "acme/1", "section_ids": ["acme/1"]}]
    base = {"retrieved": ret, "max_dense_sim": 0.8, "schema_ok": True, "schema_problems": [], "degraded": False}
    records = [
        {**base, "id": "t-1", "gate_refused": False, "parsed": {"eligibility": "Yes"}, "cited": ["[acme_Chunk1]", "acme_Chunk9"], "invented": [],
         "schema_ok": False, "schema_problems": ["malformed_citation_id"], "degraded": True},                      # bracket + one real invented id
        {**base, "id": "t-2", "gate_refused": False, "parsed": {"eligibility": "InsufficientEvidence"}, "cited": []},   # model refusal, gold in context
        {**base, "id": "t-3", "gate_refused": True, "parsed": None, "cited": [], "retrieved": []},                      # gate refusal, nothing retrieved
        {**base, "id": "t-4", "gate_refused": False, "parsed": {"eligibility": "Yes"}, "cited": ["acme_Chunk1"]},       # answered an unanswerable question
    ]
    bench = [dict(BENCH[0], id="t-1"), dict(BENCH[0], id="t-2"), dict(BENCH[1], id="t-3", gold_section_ids=["acme/2"]), dict(BENCH[2], id="t-4")]
    a = analyse(records, bench)
    assert a["citations"]["cited_ids"] == 3 and a["citations"]["strict_invented"] == 2
    assert a["citations"]["invented_that_are_only_bracket_formatting"] == 1 and a["citations"]["invented_after_removing_brackets"] == 1
    assert a["false_refusals"] == {"total": 2, "by_gate": 1, "by_model": 1, "gold_section_in_context": 1, "gold_section_ids_wrongly_gated": ["t-3"]}
    assert a["schema"]["failures"] == 1 and a["schema"]["problems"] == {"malformed_citation_id": 1} and a["schema"]["degraded_to_fallback"] == 1
    assert a["gate"]["should_refuse_passed_gate"] == [{"id": "t-4", "max_dense_sim": 0.8, "model_verdict": "Yes"}]
