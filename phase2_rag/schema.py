"""The answer format and its validator.

    {
      "eligibility": "Yes | No | Conditional | NotApplicable | InsufficientEvidence",
      "answer":      "Plain-language answer with inline citations like [daraz-returns_Chunk4].",
      "conditions":  ["Each condition with its citation [..]"],
      "exceptions":  ["Each exception or exclusion with its citation [..]"],
      "citations":   ["daraz-returns_Chunk4", "..."]
    }

NotApplicable means an informational question that is not an eligibility check.
InsufficientEvidence is the refusal / fallback value.

`validate` is hand-written (no jsonschema dependency, identical on Colab and locally) and returns a list of
problems, so the evaluation can count exactly which rule a model output broke. Compliance is the fraction of
outputs with no problems: parsed JSON, all five fields, the right types, a valid eligibility value, well-formed
citation ids.
"""
from __future__ import annotations

import json
import re

ELIGIBILITY = ["Yes", "No", "Conditional", "NotApplicable", "InsufficientEvidence"]
FIELDS = ["eligibility", "answer", "conditions", "exceptions", "citations"]
CHUNK_ID = re.compile(r"^[a-z0-9][a-z0-9-]*_Chunk\d+$")  # e.g. daraz-returns_Chunk4
INLINE_CITATION = re.compile(r"\[([a-z0-9][a-z0-9-]*_Chunk\d+)\]")

FALLBACK_ANSWER = "Insufficient evidence in the available policies."

JSON_SCHEMA = {  # documentation / external tooling; `validate` below is what the pipeline uses
    "type": "object",
    "required": FIELDS,
    "additionalProperties": False,
    "properties": {
        "eligibility": {"enum": ELIGIBILITY},
        "answer": {"type": "string"},
        "conditions": {"type": "array", "items": {"type": "string"}},
        "exceptions": {"type": "array", "items": {"type": "string"}},
        "citations": {"type": "array", "items": {"type": "string", "pattern": CHUNK_ID.pattern}},
    },
}


def fallback() -> dict:
    """The fixed refusal object: used when retrieval is too weak and when the model itself finds no evidence."""
    return {"eligibility": "InsufficientEvidence", "answer": FALLBACK_ANSWER, "conditions": [], "exceptions": [], "citations": []}


def extract_json(text: str) -> tuple[dict | None, str | None]:
    """Parse the model output. Accepts a bare object, a ```json fenced block, or an object surrounded by prose.
    Returns (object, None) or (None, reason). No repair beyond locating the outermost braces."""
    s = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, re.S)
    if fence:
        s = fence.group(1)
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        a, b = s.find("{"), s.rfind("}")
        if a < 0 or b <= a:
            return None, "no_json_object"
        try:
            obj = json.loads(s[a : b + 1])
        except json.JSONDecodeError:
            return None, "invalid_json"
    if not isinstance(obj, dict):
        return None, "not_an_object"
    return obj, None


def validate(obj: dict) -> list[str]:
    """Problems with a parsed answer (empty list == schema-compliant)."""
    problems = []
    for f in FIELDS:
        if f not in obj:
            problems.append(f"missing:{f}")
    extra = set(obj) - set(FIELDS)
    if extra:
        problems.append("extra_fields:" + ",".join(sorted(extra)))
    if "eligibility" in obj and obj["eligibility"] not in ELIGIBILITY:
        problems.append("bad_eligibility")
    if "answer" in obj and not isinstance(obj["answer"], str):
        problems.append("answer_not_string")
    for f in ("conditions", "exceptions", "citations"):
        if f in obj and not (isinstance(obj[f], list) and all(isinstance(x, str) for x in obj[f])):
            problems.append(f"{f}_not_list_of_strings")
    if isinstance(obj.get("citations"), list):
        if any(isinstance(c, str) and not CHUNK_ID.match(c) for c in obj["citations"]):
            problems.append("malformed_citation_id")
    return problems


def cited_ids(obj: dict) -> list[str]:
    """Every chunk id the answer cites: the citations list plus inline [..] marks in answer/conditions/exceptions."""
    ids = [c for c in obj.get("citations", []) if isinstance(c, str)]
    texts = [obj.get("answer", "")] + list(obj.get("conditions", [])) + list(obj.get("exceptions", []))
    for t in texts:
        if isinstance(t, str):
            ids += INLINE_CITATION.findall(t)
    seen, out = set(), []
    for i in ids:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out
