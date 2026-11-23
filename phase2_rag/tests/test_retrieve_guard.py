import json

import numpy as np
import pytest

from phase2_rag.chunk import Chunk
from phase2_rag.generate import StubGenerator, answer_question
from phase2_rag.guardrails import below_threshold, check_output
from phase2_rag.index import HashEmbedder, bm25_tokens
from phase2_rag.prompts import SYSTEM_PROMPT, build_messages
from phase2_rag.retrieve import Retriever, rrf
from phase2_rag.schema import ELIGIBILITY, FALLBACK_ANSWER, cited_ids, extract_json, fallback, validate

TEXTS = {
    "acme_Chunk1": "Items may be returned within 30 days of delivery for a full refund to the original payment method.",
    "acme_Chunk2": "We collect your email address and browsing history and share them with advertising partners.",
    "acme_Chunk3": "The limited warranty covers manufacturing defects for one year from the purchase date.",
    "acme_Chunk4": "Final sale items and gift cards cannot be returned or exchanged under any circumstance.",
}


def _chunks():
    return [Chunk(cid, "acme", "Acme", "returns", f"acme/{i}", [f"acme/{i}"], f"Section {i}", 1, 0, len(t), len(t.split()), t)
            for i, (cid, t) in enumerate(TEXTS.items(), start=1)]


def _retriever():
    emb = HashEmbedder()
    chunks = _chunks()
    vecs = emb.encode([c.embed_text() for c in chunks])
    return Retriever(chunks, vecs, [bm25_tokens(c.embed_text()) for c in chunks], emb, rrf_k=60, candidates=10)


# ------------------------------------------------------------------------------------------------ retrieval
def test_rrf_rewards_items_ranked_well_by_both_rankers():
    fused = rrf([[1, 2, 3], [3, 1, 4]], k=60)
    assert [i for i, _ in fused][:2] == [1, 3] and fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert [i for i, _ in rrf([[7], [8]], k=60)] == [7, 8]  # ties break deterministically


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_each_mode_finds_the_relevant_chunk(mode):
    r = _retriever().search("how many days do I have to return an item for a refund", k=2, mode=mode)
    assert r.hits[0].chunk.chunk_id == "acme_Chunk1" and [h.rank for h in r.hits] == [1, 2][: len(r.hits)]
    assert all(-1.0 <= h.dense_sim <= 1.0 + 1e-6 for h in r.hits)


def test_max_dense_sim_separates_covered_from_uncovered_questions_and_mode_is_validated():
    ret = _retriever()
    covered = ret.search("do you share my browsing history with advertisers", k=2, mode="dense").max_dense_sim
    off_topic = ret.search("quantum chromodynamics lattice simulation", k=2, mode="dense").max_dense_sim
    assert covered > 0.25 > off_topic  # the tau gate can separate them (hash collisions keep off-topic above zero)
    with pytest.raises(ValueError):
        ret.search("x", mode="fuzzy")


# ------------------------------------------------------------------------------------------------ schema and guardrails
GOOD = {"eligibility": "Yes", "answer": "Returns are allowed within 30 days [acme_Chunk1].", "conditions": ["Within 30 days [acme_Chunk1]"],
        "exceptions": ["Final sale items [acme_Chunk4]"], "citations": ["acme_Chunk1", "acme_Chunk4"]}


def test_validate_flags_each_rule_and_accepts_a_good_object():
    assert validate(GOOD) == [] and validate(fallback()) == []
    bad = {"eligibility": "Maybe", "answer": 3, "conditions": "x", "citations": ["not-an-id"], "extra": 1}
    problems = validate(bad)
    for p in ("bad_eligibility", "answer_not_string", "conditions_not_list_of_strings", "missing:exceptions", "malformed_citation_id"):
        assert p in problems
    assert any(p.startswith("extra_fields") for p in problems) and set(ELIGIBILITY) >= {"Yes", "No", "Conditional"}


def test_extract_json_handles_fences_prose_and_garbage():
    assert extract_json(json.dumps(GOOD))[0] == GOOD
    assert extract_json("```json\n" + json.dumps(GOOD) + "\n```")[0] == GOOD
    assert extract_json("Sure! Here you go: " + json.dumps(GOOD) + " Hope that helps.")[0] == GOOD
    assert extract_json("no json here")[1] == "no_json_object"
    assert extract_json("{broken: json,}")[1] == "invalid_json"


def test_cited_ids_include_inline_marks_once():
    assert cited_ids(GOOD) == ["acme_Chunk1", "acme_Chunk4"]
    assert cited_ids({"answer": "see [acme_Chunk9]", "conditions": [], "exceptions": [], "citations": []}) == ["acme_Chunk9"]


def test_check_output_counts_and_strips_invented_ids_but_keeps_the_raw_object():
    obj = dict(GOOD, citations=["acme_Chunk1", "acme_Chunk99"])
    res = check_output(json.dumps(obj), ["acme_Chunk1", "acme_Chunk4"])
    assert res.schema_ok and res.invented == ["acme_Chunk99"] and res.final["citations"] == ["acme_Chunk1"]
    assert res.parsed["citations"] == ["acme_Chunk1", "acme_Chunk99"]  # raw output untouched, for honest metrics


def test_unusable_output_degrades_to_the_fixed_fallback_without_repair():
    for raw in ("I cannot help with that", json.dumps({"eligibility": "Yes"})):
        res = check_output(raw, ["acme_Chunk1"])
        assert res.degraded and res.final == fallback() and not res.schema_ok
    assert check_output("I cannot help", []).valid_json is False
    assert check_output(json.dumps({"eligibility": "Yes"}), []).valid_json is True  # parsed, but not schema-compliant


def test_threshold_gate():
    assert below_threshold(0.30, 0.5) and not below_threshold(0.60, 0.5) and not below_threshold(0.0, None)


# ------------------------------------------------------------------------------------------------ prompts and pipeline
def test_prompt_shows_ids_and_metadata_and_states_the_fallback_rule():
    msgs = build_messages("Can I return a gift card?", _chunks()[:2])
    assert msgs[0]["role"] == "system" and msgs[0]["content"] == SYSTEM_PROMPT and FALLBACK_ANSWER in SYSTEM_PROMPT
    assert "[acme_Chunk1] (Acme | returns | Section 1)" in msgs[1]["content"] and "Question: Can I return a gift card?" in msgs[1]["content"]


class _CountingGenerator(StubGenerator):
    calls = 0

    def generate(self, messages):
        type(self).calls += 1
        return super().generate(messages)


def test_pipeline_gate_skips_the_llm_and_otherwise_returns_a_checked_record():
    ret, gen = _retriever(), _CountingGenerator()
    refused = answer_question("quantum chromodynamics lattice simulation", ret, gen, k=2, mode="dense", tau=0.2)
    assert refused["gate_refused"] and refused["final"] == fallback() and gen.calls == 0
    ok = answer_question("how many days do I have to return an item for a refund", ret, gen, k=2, mode="hybrid", tau=0.2)
    assert not ok["gate_refused"] and gen.calls == 1 and ok["schema_ok"] and ok["invented"] == []
    assert ok["cited"] == [ok["retrieved"][0]["chunk_id"]] and ok["latency_s"] >= 0
    cached = ret.search("how many days do I have to return an item for a refund", k=2, mode="hybrid")
    again = answer_question("ignored", ret, gen, k=2, retrieval=cached)
    assert [r["chunk_id"] for r in again["retrieved"]] == [r["chunk_id"] for r in ok["retrieved"]]  # same context for base and adapter
