import json
import random
from types import SimpleNamespace

import pytest

from phase2_rag.chunk import Chunk
from phase3_peft import build_dataset as bd

IDS = ["acme-returns_Chunk1", "acme-returns_Chunk2"]


def good(**over):
    obj = {"feasible": True, "question": "I bought a phone from Acme 5 days ago, can I return it?", "eligibility": "Yes",
           "answer": "Yes, within 30 days [acme-returns_Chunk1].", "conditions": ["Item unused [acme-returns_Chunk1]"],
           "exceptions": ["Final sale items excluded [acme-returns_Chunk2]"], "citations": ["acme-returns_Chunk1"]}
    obj.update(over)
    return obj


def check(obj, cat="eligibility", target="Yes"):
    return bd.validate_target(obj, cat, target, IDS, "Acme", obj.get("question", "") if obj else "")


def test_valid_target_recomputes_citations_from_inline_marks():
    t, reason, repaired = check(good())
    assert reason == "ok" and t["citations"] == IDS and repaired  # the listed citations missed Chunk2, which is cited inline


def test_wrong_verdict_and_unknown_id_and_company_are_dropped():
    assert check(good(eligibility="No"))[1] == "wrong_verdict"
    assert check(good(answer="Yes [acme-returns_Chunk9]."))[1] == "cites_unknown_id"
    assert check(good(question="Can I return a phone bought 5 days ago, is that allowed?"))[1] == "question_missing_company"
    assert check(None)[1] == "infeasible"


def test_bracket_copying_and_uncited_conditions_are_dropped():
    assert check(good(citations=["[acme-returns_Chunk1]"]))[1].startswith("schema")  # the exact Phase 2 failure
    assert check(good(conditions=["Item unused"]))[1] == "condition_without_citation"
    assert check(good(answer="Yes [[acme-returns_Chunk1]]."))[1] == "double_brackets"


def test_multi_exception_needs_exception_and_two_citations():
    assert check(good(), "multi_exception")[1] == "ok"
    assert check(good(exceptions=[]), "multi_exception")[1] == "multi_needs_exception_and_two_citations"
    one = good(exceptions=["Final sale excluded [acme-returns_Chunk1]"])
    assert check(one, "multi_exception")[1] == "multi_needs_exception_and_two_citations"


def chunk(i):
    return Chunk(f"d_Chunk{i}", "d", "Acme", "returns", f"d/s{i}", [f"d/s{i}"], "p", 1, 0, 1, 3, "text")


def test_build_context_forces_gold_and_extra_and_fills_with_hits():
    hits = [SimpleNamespace(chunk=chunk(i)) for i in range(1, 8)]
    ctx = bd.build_context(hits, [chunk(7)], 4, [chunk(6)], random.Random(0))
    ids = {c.chunk_id for c in ctx}
    assert len(ctx) == 4 and {"d_Chunk7", "d_Chunk6"} <= ids
    assert bd.build_context(hits, [chunk(1), chunk(2), chunk(3)], 4, [chunk(4), chunk(5)], random.Random(0)) is None


def test_build_context_position_is_shuffled_across_seeds():
    hits = [SimpleNamespace(chunk=chunk(i)) for i in range(1, 8)]
    positions = {[c.chunk_id for c in bd.build_context(hits, [chunk(1)], 4, [], random.Random(s))].index("d_Chunk1") for s in range(30)}
    assert len(positions) > 1


def test_balanced_take_is_even_over_verdicts():
    rows = [{"target": t} for t in ["Yes"] * 10 + ["No"] * 3 + ["Conditional"] * 6]
    out = bd.balanced_take(rows, 9)
    assert {t: sum(r["target"] == t for r in out) for t in ("Yes", "No", "Conditional")} == {"Yes": 3, "No": 3, "Conditional": 3}


def test_split_is_stratified_and_disjoint():
    rows = [{"id": i, "category": "a" if i % 2 else "b"} for i in range(40)]
    train, val = bd.stratified_split(rows, 0.1, 0)
    assert len(val) == 4 and {r["id"] for r in train}.isdisjoint({r["id"] for r in val}) and len(train) + len(val) == 40
    assert {r["category"] for r in val} == {"a", "b"}


def test_plan_counts_match_the_target_total():
    cfg = bd.load_cfg()
    assert sum(n for n, _ in bd.plan_counts(cfg).values()) == cfg["dataset"]["target_total"]


def test_apply_review_keeps_verified_and_applies_fixes(tmp_path):
    t = {"eligibility": "Yes", "answer": "a [x_Chunk1]", "conditions": [], "exceptions": [], "citations": ["x_Chunk1"]}
    val = [{"id": f"p3-000{i}", "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": json.dumps(t)}], "target_json": t} for i in range(1, 5)]
    vp, cp = tmp_path / "val.jsonl", tmp_path / "r.csv"
    vp.write_text("\n".join(json.dumps(v) for v in val), encoding="utf-8")
    cp.write_text("id,verified(yes/no),fixed_eligibility,fixed_answer\np3-0001,yes,,\np3-0002,no,,\np3-0003,no,Conditional,\np3-0004,,,\n", encoding="utf-8")
    res = bd.apply_review(cp, vp, tmp_path / "out.jsonl")
    out = [json.loads(x) for x in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert res["kept"] == 2 and res["corrected"] == 1 and res["dropped"] == ["p3-0002", "p3-0004"]
    fixed = next(o for o in out if o["id"] == "p3-0003")
    assert fixed["target_json"]["eligibility"] == "Conditional" and json.loads(fixed["messages"][-1]["content"])["eligibility"] == "Conditional"


def test_company_named_accepts_first_word():
    assert bd.company_named("Does Foodpanda deliver?", "Foodpanda Pakistan")
    assert not bd.company_named("Does the shop deliver?", "Foodpanda Pakistan")


def test_memo_client_replays_answers_across_models_and_stops_cleanly(tmp_path):
    from common.llm_client import QuotaExhausted

    class Fake:
        def __init__(self, model, fail=False):
            self.model, self.calls, self.fail = model, 0, fail

        def complete(self, prompt, system=None, json_mode=False, temperature=None):
            self.calls += 1
            if self.fail:
                raise RuntimeError("HTTP 429")
            return SimpleNamespace(text=f"answer to {prompt}", cached=False)

    path = tmp_path / "memo.jsonl"
    a = bd.MemoClient(Fake("model-a"), path)
    assert a.complete("p1").text == "answer to p1" and a.last_model == "model-a"
    b_fake = Fake("model-b")
    b = bd.MemoClient(b_fake, path)  # a new run with a second model
    assert b.complete("p1").text == "answer to p1" and b.last_model == "model-a" and b_fake.calls == 0  # replayed, credited to the first model
    assert b.complete("p2").text == "answer to p2" and b.last_model == "model-b" and b_fake.calls == 1
    with pytest.raises(QuotaExhausted):
        bd.MemoClient(Fake("model-c", fail=True), path).complete("p3")


def test_memo_client_reuses_answers_cached_under_another_model(tmp_path):
    class Inner:
        default_temperature = 0.3

        def __init__(self):
            self.model, self.calls, self._cache = "model-b", 0, {}

        def _key(self, prompt, system, json_mode, temp):
            return f"{self.model}|{prompt}|{json_mode}|{temp}"

        def complete(self, *a, **k):
            self.calls += 1
            return SimpleNamespace(text="fresh", cached=False)

    inner = Inner()
    inner._cache["model-a|p1|True|0.4"] = "cached by a"
    m = bd.MemoClient(inner, tmp_path / "memo.jsonl", probe_models=["model-a", "model-b"])
    r = m.complete("p1", "sys", json_mode=True, temperature=0.4)
    assert r.text == "cached by a" and inner.calls == 0 and m.last_model == "model-a" and inner.model == "model-b"  # the client's own model is restored
    assert bd.MemoClient(inner, tmp_path / "memo.jsonl").memo  # and the hit was persisted in the memo


def test_nli_judge_checks_conditions_and_exceptions_and_ignores_the_answer_sentence_unless_alone():
    class V:
        model_name, threshold = "stub", 0.5

        def entail_probs(self, pairs):
            return [0.9 if "within 30 days" in h else 0.01 for _, h in pairs]

    chunk = SimpleNamespace(chunk_id="a_Chunk1", text="Returns are accepted within 30 days of delivery.")
    j = bd.NLIJudge(V())
    t = {"eligibility": "Yes", "answer": "If you are lucky you may return it [a_Chunk1].", "conditions": ["Returns are accepted within 30 days [a_Chunk1]"],
         "exceptions": [], "citations": ["a_Chunk1"]}
    assert j.supported_fraction([chunk], t) == 1.0  # the odd answer sentence is not what is checked
    only_answer = {**t, "conditions": [], "answer": "Returns are accepted within 30 days [a_Chunk1]."}
    assert j.supported_fraction([chunk], only_answer) == 1.0  # nothing else to check, so the answer is checked
    assert j.supported_fraction([chunk], {**only_answer, "answer": "Refunds take a year to arrive [a_Chunk1]."}) == 0.0


def test_single_source_example_gets_its_missing_condition_citation_added():
    obj = good(conditions=["Item unused"], exceptions=["Final sale items excluded"], answer="Yes, within 30 days.", citations=[])
    t, reason, repaired = bd.validate_target(obj, "eligibility", "Yes", ["acme-returns_Chunk1"], "Acme", obj["question"])
    assert reason == "ok" and repaired
    assert t["conditions"] == ["Item unused [acme-returns_Chunk1]"] and t["exceptions"] == ["Final sale items excluded [acme-returns_Chunk1]"]
    assert t["answer"].endswith("[acme-returns_Chunk1]") and t["citations"] == ["acme-returns_Chunk1"]
    two = bd.validate_target(obj, "eligibility", "Yes", IDS, "Acme", obj["question"])
    assert two[1] == "condition_without_citation"  # with two possible sources the citation is not guessed


def test_placeholder_conditions_and_exceptions_are_removed():
    for text in ("None.", "None [acme-returns_Chunk1]", "[] [acme-returns_Chunk1]", "N/A", "No exceptions apply [acme-returns_Chunk1]"):
        assert bd.is_placeholder(text), text
    assert not bd.is_placeholder("Items must be unused [acme-returns_Chunk1]")
    obj = good(exceptions=["None. [acme-returns_Chunk1]", "Final sale items excluded [acme-returns_Chunk2]"])
    t, reason, _ = check(obj)
    assert reason == "ok" and t["exceptions"] == ["Final sale items excluded [acme-returns_Chunk2]"]
    t2, reason2, _ = check(good(exceptions=["[] [acme-returns_Chunk1]"]))
    assert reason2 == "ok" and t2["exceptions"] == []


def test_apply_review_can_fix_conditions_and_exceptions(tmp_path):
    t = {"eligibility": "Yes", "answer": "a [x_Chunk1]", "conditions": ["c1 [x_Chunk1]", "c2 [x_Chunk1]"], "exceptions": ["junk [x_Chunk1]"], "citations": ["x_Chunk1"]}
    val = [{"id": "p3-0001", "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": json.dumps(t)}], "target_json": t}]
    vp, cp = tmp_path / "val.jsonl", tmp_path / "r.csv"
    vp.write_text(json.dumps(val[0]), encoding="utf-8")
    cp.write_text('id,verified(yes/no),fixed_eligibility,fixed_answer,fixed_conditions,fixed_exceptions\np3-0001,no,,,c9 [x_Chunk1] | c8 [x_Chunk1],-\n', encoding="utf-8")
    assert bd.apply_review(cp, vp, tmp_path / "o.jsonl")["corrected"] == 1
    out = json.loads((tmp_path / "o.jsonl").read_text())
    assert out["target_json"]["conditions"] == ["c9 [x_Chunk1]", "c8 [x_Chunk1]"] and out["target_json"]["exceptions"] == []
    assert json.loads(out["messages"][-1]["content"])["exceptions"] == []
