"""Structure checks on the committed benchmark (test.jsonl / dev.jsonl). They protect the evaluation from malformed or
leaking gold data; whether the gold labels are *right* is the author's hand review, not something a test can decide."""
import json
import re
from pathlib import Path

import pytest

from phase2_rag.schema import ELIGIBILITY

BENCH = Path(__file__).resolve().parents[1] / "benchmark"
FIELDS = {"id", "question", "type", "tags", "gold_eligibility", "gold_section_ids", "gold_conditions", "gold_exceptions", "gold_answer", "verified"}


def _load(split):
    return [json.loads(x) for x in (BENCH / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


@pytest.mark.parametrize("split,n,mix", [("test", 45, {"eligibility": 25, "informational": 10, "should_refuse": 10}),
                                         ("dev", 15, {"eligibility": 7, "informational": 3, "should_refuse": 5})])
def test_split_has_the_planned_size_and_mix_and_every_row_is_verified(split, n, mix):
    rows = _load(split)
    assert len(rows) == n and {t: sum(r["type"] == t for r in rows) for t in mix} == mix
    assert all(r["verified"] is True for r in rows), [r["id"] for r in rows if not r["verified"]]


@pytest.mark.parametrize("split", ["test", "dev"])
def test_rows_are_well_formed(split):
    rows = _load(split)
    assert len({r["id"] for r in rows}) == len(rows) and all(FIELDS <= set(r) for r in rows)
    for r in rows:
        assert r["gold_eligibility"] in ELIGIBILITY and r["question"].strip() and r["gold_answer"].strip()
        if r["type"] == "should_refuse":
            assert r["gold_eligibility"] == "InsufficientEvidence" and r["gold_section_ids"] == []
        else:
            assert r["gold_section_ids"] and r["gold_eligibility"] != "InsufficientEvidence"
            assert (r["type"] == "informational") == (r["gold_eligibility"] == "NotApplicable")
        assert not re.search(r"akram|rawalpindi|46620", json.dumps(r), re.I)  # no personal data in any gold field


def test_test_and_dev_share_no_question_and_no_gold_section():
    t, d = _load("test"), _load("dev")
    assert not ({r["question"] for r in t} & {r["question"] for r in d})
    assert not ({s for r in t for s in r["gold_section_ids"]} & {s for r in d for s in r["gold_section_ids"]})


def test_eligibility_labels_are_roughly_balanced_and_special_cases_are_present():
    rows = [r for r in _load("test") if r["type"] == "eligibility"]
    counts = {e: sum(r["gold_eligibility"] == e for r in rows) for e in ("Yes", "No", "Conditional")}
    assert min(counts.values()) >= 5, counts  # no class is nearly absent
    assert sum("exception" in r["tags"] for r in rows) >= 5 and sum("cross_doc" in r["tags"] for r in rows) >= 3


def test_gold_sections_exist_in_the_ingested_corpus_when_it_is_available():
    from common.paths import data_root

    sec_dir = data_root() / "phase2" / "sections"
    if not sec_dir.exists() or not any(sec_dir.glob("*.jsonl")):
        pytest.skip("corpus not ingested on this machine")
    ids = {json.loads(l)["section_id"] for p in sec_dir.glob("*.jsonl") for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}
    missing = [(r["id"], s) for sp in ("test", "dev") for r in _load(sp) for s in r["gold_section_ids"] + ([r["trap_section_id"]] if r.get("trap_section_id") else []) if s not in ids]
    assert not missing, missing


def test_corpus_check_flags_missing_and_changed_gold_sections():
    from phase2_rag.benchmark.check_corpus import compare

    review = [
        {"id": "a", "gold_section_ids": "x/1", "gold_section_text": "Items may be returned  within 30 days."},
        {"id": "b", "gold_section_ids": "x/2", "gold_section_text": "Original text of section two."},
        {"id": "c", "gold_section_ids": "x/3", "gold_section_text": "Anything"},
        {"id": "d", "gold_section_ids": "", "gold_section_text": ""},  # refusal question: skipped
    ]
    sections = {"x/1": "items may be returned within 30 days.", "x/2": "A different regional version of section two."}
    res = compare(review, sections)
    assert [r["id"] for r in res["ok"]] == ["a"] and [r["id"] for r in res["changed"]] == ["b"] and [r["id"] for r in res["missing"]] == ["c"]
