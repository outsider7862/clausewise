"""Guardrails around the generator. Two levels of fallback, plus post-checks.

1. Retrieval level: if the best dense cosine similarity between the question and any chunk is below tau, the
   question is not covered by the corpus. Return the fixed fallback WITHOUT calling the LLM. tau is tuned on the
   dev set only (phase2_rag/evaluate.py), never on the test set.
2. Generation level: the model may itself return InsufficientEvidence (the prompt tells it to).

Post-checks on the raw model output: parse the JSON, validate the schema, and check that every cited chunk id was
actually retrieved. Invented ids are counted and stripped from the citation list.

Evaluation mode makes NO repair attempts, so JSON validity and schema compliance are reported as the model really
behaves. App mode may do one repair retry (`repair_prompt`); report that separately if it is used.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from phase2_rag.prompts import REPAIR_PROMPT
from phase2_rag.schema import cited_ids, extract_json, fallback, validate


def below_threshold(max_dense_sim: float, tau: float | None) -> bool:
    """True when retrieval is too weak to answer (refuse without calling the LLM). tau=None disables the gate."""
    return tau is not None and max_dense_sim < tau


@dataclass
class GuardResult:
    raw: str
    parsed: dict | None  # the model's object exactly as parsed (None if no JSON)
    parse_error: str | None
    schema_problems: list[str] = field(default_factory=list)
    valid_json: bool = False
    schema_ok: bool = False
    cited: list[str] = field(default_factory=list)
    invented: list[str] = field(default_factory=list)  # cited ids that were not in the retrieved set
    final: dict = field(default_factory=fallback)  # what the user sees: cleaned answer, or the fallback if unusable
    degraded: bool = False  # True when `final` is the fallback because the output was unusable


def check_output(raw: str, retrieved_ids: list[str]) -> GuardResult:
    obj, err = extract_json(raw)
    res = GuardResult(raw=raw, parsed=obj, parse_error=err, valid_json=obj is not None)
    if obj is None:
        res.degraded = True
        return res
    res.schema_problems = validate(obj)
    res.schema_ok = not res.schema_problems
    res.cited = cited_ids(obj)
    allowed = set(retrieved_ids)
    res.invented = [c for c in res.cited if c not in allowed]
    if not res.schema_ok:
        res.degraded = True
        return res
    clean = dict(obj)
    clean["citations"] = [c for c in obj["citations"] if c in allowed]  # invented ids are stripped, and counted above
    res.final = clean
    return res


def repair_prompt(res: GuardResult) -> str:
    problems = res.parse_error or ", ".join(res.schema_problems) or "unknown problem"
    return REPAIR_PROMPT.format(problems=problems)
