"""Every prompt in the project lives here: the generator prompt (shared by Phase 2 and the Phase 3 fine-tuning
data, so training and inference see exactly the same instructions) and the judge prompts used by evaluation."""
from __future__ import annotations

from phase2_rag.schema import FALLBACK_ANSWER

SYSTEM_PROMPT = f"""You are a policy assistant. You answer questions about consumer policies (returns, refunds, warranties, terms of service, privacy) using ONLY the policy excerpts provided in the user message.

Rules:
1. Use only the excerpts. Never use outside knowledge. If the excerpts do not answer the question, set "eligibility" to "InsufficientEvidence", set "answer" to "{FALLBACK_ANSWER}", and leave the lists empty.
2. Answer for the company the question is about. Do not apply one company's policy to another.
3. Cite every claim with the chunk id exactly as it appears in square brackets before an excerpt, for example [daraz-returns_Chunk4]. Never invent a chunk id.
4. State every condition and every exception or exclusion that applies, each with its citation. If an exception could change the answer, say so.
5. Reply with a single JSON object and nothing else, using exactly these fields:
{{
  "eligibility": "Yes" | "No" | "Conditional" | "NotApplicable" | "InsufficientEvidence",
  "answer": "short plain-language answer with inline citations like [chunk_id]",
  "conditions": ["each condition, with its citation"],
  "exceptions": ["each exception or exclusion, with its citation"],
  "citations": ["every chunk id you used"]
}}
"eligibility" means: "Yes" = the policy clearly allows it; "No" = the policy clearly does not allow it; "Conditional" = it depends on stated conditions; "NotApplicable" = the question is informational, not an eligibility check; "InsufficientEvidence" = the excerpts do not cover it."""


def format_context(chunks) -> str:
    """Excerpts with their id and metadata. `chunks` are Chunk objects (or anything with the same attributes)."""
    blocks = []
    for c in chunks:
        blocks.append(f"[{c.chunk_id}] ({c.company} | {c.policy_type} | {c.section_path})\n{c.text}")
    return "\n\n".join(blocks)


def build_messages(question: str, chunks) -> list[dict]:
    user = f"Policy excerpts:\n\n{format_context(chunks)}\n\nQuestion: {question}\n\nAnswer with the JSON object only."
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


REPAIR_PROMPT = (
    "Your previous reply was not a valid answer ({problems}). Reply again with ONLY the JSON object described in the "
    "instructions, using chunk ids exactly as given in the excerpts."
)

# ---------------------------------------------------------------------------------------------- judge prompts
JUDGE_SYSTEM = "You are a strict, careful evaluator of answers about consumer policies. Reply with JSON only."

FAITHFULNESS_JUDGE = """Below are policy excerpts and an answer written from them.

Excerpts:
{context}

Answer to check:
{answer}

Split the answer into its individual factual claims (conditions, exceptions and the main verdict each count as claims).
For each claim decide whether the excerpts SUPPORT it. A claim that is true in general but not stated in the excerpts is NOT supported.
Return JSON: {{"claims": [{{"claim": "...", "supported": true|false}}, ...]}}"""

EXCEPTION_JUDGE = """A policy question has a gold list of exceptions or exclusions that matter to the answer. Decide, for each gold exception, whether the system answer mentions it (same meaning, wording may differ).

Gold exceptions:
{gold}

System answer (answer text, conditions and exceptions):
{system}

Return JSON: {{"covered": [true|false, ...]}} with exactly one entry per gold exception, in the same order."""
