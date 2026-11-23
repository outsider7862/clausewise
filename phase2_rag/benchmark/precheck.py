"""Pre-screen the drafted benchmark with a different model family, so the author's hand review goes to real judgement calls.

The drafts come from the teacher (Groq). This pass asks the judge model (Gemini) to read the gold section and say what the
correct verdict and answer are, using only that section. It then:
  * marks each answerable question `auto_check = ok | suspect` (+ `auto_note` saying why),
  * replaces a broken draft `gold_answer` (a copy of the question, or too short) with the judge's answer,
  * never sets `verified`: only the author's review does that.

Run:  python -m phase2_rag.benchmark.precheck
"""
from __future__ import annotations

import json
import re

from common.llm_client import LLMClient
from common.logging import get_logger
from common.paths import subdir
from phase2_rag.benchmark.draft import OUT, SYSTEM, write_review
from phase2_rag.chunk import load_sections

log = get_logger("precheck")

PROMPT = """Policy section from {company} titled "{path}":
\"\"\"
{text}
\"\"\"

Question: {question}
Draft verdict: {eligibility}
Draft answer: {answer}

Using ONLY this section, decide:
1. the correct eligibility: "Yes" (clearly allowed), "No" (clearly not allowed), "Conditional" (depends on stated conditions) or "NotApplicable" (an informational question, not an eligibility ruling);
2. whether the question can be answered from this section at all;
3. a correct gold answer in 1 to 3 sentences (do not repeat the question);
4. the conditions and the exceptions or exclusions in the section that matter for this question.
Return JSON: {{"eligibility": "...", "answerable_from_section": true|false, "gold_answer": "...", "conditions": ["..."], "exceptions": ["..."], "issue": "short note, empty if none"}}"""


def broken_answer(question: str, answer: str) -> bool:
    norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
    a, q = norm(answer), norm(question)
    return len(a.split()) < 5 or a == q or q in a or SequenceLikeQuestion(a, q)


def SequenceLikeQuestion(a: str, q: str) -> bool:
    """True when the 'answer' is mostly the question reworded (shares most of its words)."""
    qa, aw = set(q.split()), set(a.split())
    return bool(qa) and len(qa & aw) / len(qa) > 0.8 and len(aw) <= len(qa) * 1.3


def precheck_item(item: dict, section: dict, judge: dict) -> dict:
    item = dict(item)
    notes = []
    ok = True
    if judge.get("answerable_from_section") is False:
        ok = False
        notes.append("judge: not answerable from the gold section" + (f" ({judge.get('issue')})" if judge.get("issue") else ""))
    if judge.get("eligibility") and judge["eligibility"] != item["gold_eligibility"]:
        ok = False
        notes.append(f"judge says {judge['eligibility']}, draft says {item['gold_eligibility']}")
    if broken_answer(item["question"], item["gold_answer"]):
        if judge.get("gold_answer") and not broken_answer(item["question"], judge["gold_answer"]):
            item["gold_answer"] = judge["gold_answer"].strip()
            notes.append("gold_answer was broken; replaced with the judge's")
        else:
            ok = False
            notes.append("gold_answer broken and judge gave no usable replacement")
    if not item["gold_conditions"] and judge.get("conditions"):
        item["gold_conditions"] = [str(x) for x in judge["conditions"]]
    if not item["gold_exceptions"] and judge.get("exceptions") and "exception" in item.get("tags", []):
        item["gold_exceptions"] = [str(x) for x in judge["exceptions"]]
    item["auto_check"] = "ok" if ok else "suspect"
    item["auto_note"] = "; ".join(notes)
    return item


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="override the judge model id (a model with its own free-tier quota)")
    client = LLMClient("judge", model=ap.parse_args().model)
    sections = {s["section_id"]: s for doc in load_sections(subdir("phase2", "sections")).values() for s in doc}
    bench = {}
    for split in ("test", "dev"):
        rows = [json.loads(x) for x in (OUT / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        out = []
        for it in rows:
            if it["type"] == "should_refuse" or not it["gold_section_ids"]:
                out.append(dict(it, auto_check="n/a", auto_note="hand-written refusal question; check it is really not covered"))
                continue
            sec = sections[it["gold_section_ids"][0]]
            prompt = PROMPT.format(company=sec["company"], path=sec["section_path"], text=sec["text"][:6000], question=it["question"],
                                   eligibility=it["gold_eligibility"], answer=it["gold_answer"])
            try:
                judge = json.loads(client.complete(prompt, SYSTEM, json_mode=True, temperature=0.0).text)
            except (ValueError, KeyError):
                judge = None
            if isinstance(judge, list) and len(judge) == 1:  # some models wrap the object in a list
                judge = judge[0]
            if not isinstance(judge, dict):
                out.append(dict(it, auto_check="suspect", auto_note="judge reply was not usable", auto_check_model=client.model))
                continue
            out.append(dict(precheck_item(it, sec, judge), auto_check_model=client.model))
        (OUT / f"{split}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
        bench[split] = out
        log.info("%s: %s (judge model %s)", split, {k: sum(x["auto_check"] == k for x in out) for k in ("ok", "suspect", "n/a")}, client.model)
    write_review(bench, sections)


if __name__ == "__main__":
    main()
