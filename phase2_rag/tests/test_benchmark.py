import pytest

from phase2_rag.benchmark.apply_review import apply_review
from phase2_rag.benchmark.draft import spread
from phase2_rag.benchmark.precheck import broken_answer, precheck_item

Q = "I bought headphones 10 days ago and opened the box. Can I return them?"


def _item(**kw):
    base = {"id": "t-001", "question": Q, "type": "eligibility", "tags": [], "gold_eligibility": "Yes", "gold_section_ids": ["acme/1"],
            "gold_conditions": [], "gold_exceptions": [], "gold_answer": "Yes, within 14 days if unused.", "verified": False}
    return {**base, **kw}


# ------------------------------------------------------------------------------------------------ answer repair
def test_broken_answers_are_detected_copies_and_stubs_but_not_real_answers():
    assert broken_answer(Q, Q)  # the exact failure seen in the first draft: answer == question
    assert broken_answer(Q, "I bought headphones 10 days ago and opened the box, can I return them")
    assert broken_answer(Q, "Yes.")
    assert not broken_answer(Q, "Yes, opened headphones can be returned within 14 days if they are in good condition.")


def test_precheck_replaces_a_broken_answer_and_flags_verdict_disagreement():
    judge = {"eligibility": "Yes", "answerable_from_section": True, "gold_answer": "Yes, within 14 days if unused.", "conditions": ["unused"], "exceptions": []}
    fixed = precheck_item(_item(gold_answer=Q), {}, judge)
    assert fixed["auto_check"] == "ok" and fixed["gold_answer"] == "Yes, within 14 days if unused." and fixed["gold_conditions"] == ["unused"]
    assert not fixed["verified"]  # only the author's review sets this
    bad = precheck_item(_item(), {}, dict(judge, eligibility="No"))
    assert bad["auto_check"] == "suspect" and "judge says No" in bad["auto_note"]
    assert precheck_item(_item(), {}, dict(judge, answerable_from_section=False))["auto_check"] == "suspect"


def test_exceptions_are_filled_from_the_judge_only_for_exception_items():
    judge = {"eligibility": "Yes", "answerable_from_section": True, "gold_answer": "Yes, within 14 days if unused.", "exceptions": ["final sale items"]}
    assert precheck_item(_item(tags=["exception"]), {}, judge)["gold_exceptions"] == ["final sale items"]
    assert precheck_item(_item(), {}, judge)["gold_exceptions"] == []


# ------------------------------------------------------------------------------------------------ review application
def test_review_verifies_fixes_and_drops_rows():
    rows = [_item(id="a"), _item(id="b"), _item(id="c"), _item(id="d")]
    review = {
        "a": {"verified(yes/no)": "yes", "notes": "ok"},
        "b": {"verified(yes/no)": "yes", "fixed_question": "New question?", "fixed_eligibility": "Conditional", "fixed_gold_answer": "It depends."},
        "c": {"verified(yes/no)": "drop"},
        "d": {"verified(yes/no)": ""},
    }
    out, stats = apply_review(rows, review)
    by = {r["id"]: r for r in out}
    assert set(by) == {"a", "b", "d"} and by["a"]["verified"] is True and by["d"]["verified"] is False
    assert by["b"]["question"] == "New question?" and by["b"]["gold_eligibility"] == "Conditional" and by["b"]["gold_answer"] == "It depends."
    assert stats["dropped"] == 1 and stats["verified"] == 2 and stats["unverified"] == 1
    with pytest.raises(ValueError):
        apply_review([_item(id="x")], {"x": {"verified(yes/no)": "yes", "fixed_eligibility": "Maybe"}})


# ------------------------------------------------------------------------------------------------ section sampling
def test_spread_samples_across_documents_and_respects_the_per_document_cap():
    import random

    pool = [{"doc_id": f"d{i % 3}", "section_id": f"d{i % 3}/s{i}"} for i in range(30)]
    used: dict[str, int] = {}
    picked = spread(pool, 9, random.Random(0), used, max_per_doc=3)
    assert len(picked) == 9 and all(v <= 3 for v in used.values()) and len({p["doc_id"] for p in picked}) == 3
    assert len({p["section_id"] for p in picked}) == 9  # no section twice


def test_a_correction_marked_no_counts_as_verified_after_correction_but_no_without_a_fix_does_not():
    rows = [_item(id="a"), _item(id="b"), _item(id="c", tags=["cross_doc"], trap_section_id="other/1")]
    review = {
        "a": {"verified(yes/no)": "no", "fixed_eligibility": "No", "notes": "draft misread the section"},
        "b": {"verified(yes/no)": "no"},
        "c": {"verified(yes/no)": "yes", "fixed_gold_conditions": "first | second", "fixed_gold_exceptions": "NONE", "fixed_gold_section_ids": "x/1;x/2",
              "fixed_tags": "NONE", "fixed_trap_section_id": "NONE"},
    }
    out, stats = apply_review(rows, review)
    by = {r["id"]: r for r in out}
    assert by["a"]["verified"] is True and by["a"]["gold_eligibility"] == "No" and by["b"]["verified"] is False
    assert by["c"]["gold_conditions"] == ["first", "second"] and by["c"]["gold_exceptions"] == [] and by["c"]["gold_section_ids"] == ["x/1", "x/2"]
    assert by["c"]["tags"] == [] and "trap_section_id" not in by["c"]
    assert stats["verified"] == 2 and stats["unverified"] == 1
