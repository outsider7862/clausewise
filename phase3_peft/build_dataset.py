"""Build the Phase 3 instruction dataset: (system prompt + retrieved excerpts + question) -> structured JSON answer.

Why this shape: the base model's two Phase 2 failures were the 5-way verdict (it only said Yes or refused) and
citation format (it copied the square brackets). So every training example is a real inference-time prompt (the same
`SYSTEM_PROMPT` and `build_messages` as phase2_rag, contexts from the real retriever) with a target that shows the
right verdict, the right citation format and the exception clauses.

Two stages, both resumable (the LLM client caches every call on disk, so a daily-quota stop is just re-run later):

    generate   the teacher LLM writes a question and a target answer from the gold excerpt(s) of one source chunk.
               Needs only the chunk file. Writes DATA_ROOT/phase3/generated.jsonl.
    assemble   retrieves the real context for each question, forces the gold excerpt(s) in and shuffles their position,
               validates every target, filters leakage against the benchmark, splits 90/10 and writes
               train.jsonl / val.jsonl plus val_review.csv for hand verification.
    apply-review   applies the author's verdicts from val_review.csv (keeps verified rows only).

Categories (configs/phase3.yaml `dataset.mix`): eligibility, informational, insufficient (the excerpts do not answer),
multi_exception (answer needs two excerpts and states an exception), hard_negative (a near-miss policy of another
company is in the context).

Validation drops an example when: the target is not schema-valid, has the wrong verdict, cites an id that was not given,
has a condition or exception without a citation, the question does not name the company, the judge finds the claims
unsupported by the cited excerpts, the question is too close to a benchmark question (cosine > leakage_cosine) or to
another training question, or the prompt does not fit max_seq_len. Drop counts per reason go to results/phase3/.

The benchmark's gold sections are never used as sources, so no training example is built from text the evaluation asks about.

Run:  python -m phase3_peft.build_dataset generate [--model ID] [--smoke]
      python -m phase3_peft.build_dataset assemble [--judge-model ID | --nli | --no-judge] [--smoke]
      python -m phase3_peft.build_dataset apply-review --csv PATH
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from common.llm_client import QuotaExhausted
from common.logging import get_logger, save_json_with_config
from common.paths import REPO_ROOT, results_dir, subdir
from phase2_rag.benchmark.draft import EXC_CUE, RULE_CUE, SKIP_PATH, spread
from phase2_rag.chunk import Chunk, load_chunks
from phase2_rag.prompts import FAITHFULNESS_JUDGE, JUDGE_SYSTEM, build_messages
from phase2_rag.schema import CHUNK_ID, ELIGIBILITY, FALLBACK_ANSWER, INLINE_CITATION, extract_json, fallback, validate

log = get_logger("build_dataset")
CFG_PATH = REPO_ROOT / "configs" / "phase3.yaml"
REVIEW_CSV = REPO_ROOT / "phase3_peft" / "dataset" / "val_review.csv"
TEACHER_SYSTEM = "You write training data for a consumer-policy assistant. Reply with JSON only."
ELIG_TYPES = ("returns", "refund", "warranty", "tos")
MEANING = {"Yes": "the policy clearly allows it", "No": "the policy clearly does not allow it", "Conditional": "it depends on conditions stated in the excerpts"}
CATEGORIES = ("eligibility", "informational", "insufficient", "multi_exception", "hard_negative")


def load_cfg() -> dict:
    return yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))


def phase3_dir(smoke: bool) -> Path:
    return subdir("smoke", "phase3") if smoke else subdir("phase3")


# ------------------------------------------------------------------------------------------------ prompts
ANSWER_PROMPT = """Policy excerpts, each starting with its id in square brackets:

{context}

Write ONE realistic customer question and the correct structured answer.
{task}
Rules:
- The question is 1 or 2 sentences, in the first person, with concrete details, and it names {company}. Do not mention excerpt ids or section titles.
- Answer using ONLY the excerpts. Cite with ids exactly as shown, in square brackets, for example [{example_id}]. Never use an id that is not shown.
- "answer": 1 to 3 sentences with inline citations. "conditions": the conditions that apply, each with its citation. "exceptions": the exceptions or exclusions that matter, each with its citation ([] if none).
- "citations": every id you used.
Return JSON: {{"feasible": true, "question": "...", "eligibility": "{value}", "answer": "...", "conditions": ["..."], "exceptions": ["..."], "citations": ["..."]}}
If the excerpts cannot support this, return {{"feasible": false}}."""

TASK_TEXT = {
    "eligibility": 'The correct "eligibility" value must be "{target}" ({meaning}). For "Conditional", the fact that decides the outcome must be missing from the question.',
    "hard_negative": 'The correct "eligibility" value must be "{target}" ({meaning}). Name {company} clearly: another company has a similar policy, and a wrong answer would use that one. Every item in "conditions" and "exceptions" must end with its citation, for example "... [id]".',
    "multi_exception": 'The scenario must hinge on an exception or exclusion stated in the excerpts, and the answer must use both excerpts. The correct "eligibility" value must be "{target}" ({meaning}). "exceptions" must not be empty. Every item in "conditions" and "exceptions" must end with its citation, for example "... [id]".',
    "informational": 'Ask an informational question (not a ruling on the user\'s own case) that the excerpts answer directly, for example "What data does X share with advertisers?". "eligibility" must be "NotApplicable"; "conditions" and "exceptions" may be empty.',
}

UNANSWERED_PROMPT = """Policy excerpt from {company} ({ptype}), section "{path}":
\"\"\"
{text}
\"\"\"

Write a realistic customer question about {company} that is closely related to this topic but that this excerpt does NOT answer: it asks for a specific detail, number, product or situation the excerpt never mentions. It must still be answerable in principle by some {company} policy.
Mention {company} by name. Return JSON: {{"feasible": true, "question": "..."}}"""

OFFTOPIC_PROMPT = """Write {n} diverse everyday questions that have nothing to do with consumer policies, returns, warranties, privacy or terms of service (theme: {theme}). Return JSON: {{"questions": ["...", "..."]}}"""
OFFTOPIC_THEMES = ["cooking and food", "geography and travel facts", "programming", "sports and games", "health and fitness", "maths and science", "history and culture", "music and movies"]

COVERS_PROMPT = """Policy excerpts:

{context}

Question: {question}

Do the excerpts contain enough information to answer the question? Answer "no" if the answer would need a fact the excerpts do not state.
Return JSON: {{"answerable": true|false}}"""


# ------------------------------------------------------------------------------------------------ pure helpers (unit-tested)
def company_named(question: str, company: str) -> bool:
    q = question.lower()
    return company.lower() in q or company.lower().split()[0] in q


PLACEHOLDERS = {"", "none", "na", "nil", "noexceptions", "noexception", "noconditions", "nocondition", "notapplicable", "nothing", "noneapply", "nonestated", "noexceptionsapply", "noexceptionapplies", "noconditionsapply", "noneapplicable"}


def is_placeholder(item: str) -> bool:
    """True for an 'empty' list entry such as "None.", "N/A [x_Chunk1]" or "[] [x_Chunk1]"."""
    bare = re.sub(r"\[[a-z0-9][a-z0-9-]*_Chunk\d+\]", "", item)
    return re.sub(r"[\[\]\s.\-,;:()/]", "", bare).lower() in PLACEHOLDERS


def validate_target(obj: dict | None, category: str, target: str, allowed_ids: list[str], company: str, question: str) -> tuple[dict | None, str, bool]:
    """Check a teacher output for an answerable example. Returns (clean target or None, drop reason or "ok", citations_repaired).

    The citations list is recomputed from the inline [id] marks (one deterministic rule, so the target always follows the
    format the model must learn). Everything else must be right as written."""
    if not obj or not obj.get("feasible"):
        return None, "infeasible", False
    q = str(obj.get("question", "")).strip()
    if not 15 <= len(q) <= 500:
        return None, "bad_question_length", False
    if not company_named(q, company):
        return None, "question_missing_company", False
    t = {k: obj.get(k) for k in ("eligibility", "answer", "conditions", "exceptions", "citations")}
    for f in ("conditions", "exceptions", "citations"):
        if t[f] is None:
            t[f] = []
    problems = validate(t)
    if problems:
        return None, "schema:" + problems[0].split(":")[0], False
    for f in ("conditions", "exceptions"):  # teachers sometimes write "None [id]" or "[] [id]" for an empty list: that is not a condition
        t[f] = [c for c in t[f] if not is_placeholder(c)]
    if t["eligibility"] != target:
        return None, "wrong_verdict", False
    for text in [t["answer"]] + t["conditions"] + t["exceptions"]:
        if "[[" in text or "]]" in text:
            return None, "double_brackets", False
    if not t["answer"].strip():
        return None, "empty_answer", False
    inline_all = []
    for text in [t["answer"]] + t["conditions"] + t["exceptions"]:
        inline_all += INLINE_CITATION.findall(text)
    if any(i not in allowed_ids for i in inline_all + t["citations"]):
        return None, "cites_unknown_id", False
    added = False
    if len(allowed_ids) == 1:  # one source excerpt: a missing citation on a condition or exception can only mean that excerpt, so add it
        for f in ("conditions", "exceptions"):
            fixed = [c if INLINE_CITATION.search(c) else f"{c.rstrip()} [{allowed_ids[0]}]" for c in t[f]]
            added = added or fixed != t[f]
            t[f] = fixed
        if not inline_all and (t["conditions"] or t["exceptions"] or t["answer"].strip()):
            t["answer"] = f"{t['answer'].rstrip()} [{allowed_ids[0]}]"
            inline_all = [allowed_ids[0]]
            added = True
    if any(not INLINE_CITATION.search(c) for c in t["conditions"] + t["exceptions"]):
        return None, "condition_without_citation", False
    inline_all = []
    for text in [t["answer"]] + t["conditions"] + t["exceptions"]:
        inline_all += INLINE_CITATION.findall(text)
    if not inline_all:
        return None, "no_inline_citation", False
    ordered = list(dict.fromkeys(inline_all))
    repaired = added or ordered != t["citations"]
    t["citations"] = ordered
    if category == "multi_exception" and (not t["exceptions"] or len(ordered) < 2):
        return None, "multi_needs_exception_and_two_citations", repaired
    return {**t, "question": q}, "ok", repaired


def build_context(hits: list, gold: list[Chunk], k: int, extra: list[Chunk], rng: random.Random) -> list[Chunk] | None:
    """k excerpts: the required ones (gold + extra) plus the best retrieved others, in a shuffled order. None if they do not fit."""
    required = list(gold) + list(extra)
    if len(required) > k:
        return None
    ids = {c.chunk_id for c in required}
    chosen = required + [h.chunk for h in hits if h.chunk.chunk_id not in ids][: k - len(required)]
    rng.shuffle(chosen)
    return chosen


def near_miss(gold: Chunk, chunks: list[Chunk], retriever) -> Chunk | None:
    """The chunk most similar to the gold one that belongs to a DIFFERENT company, preferring the same policy type."""
    hits = retriever.search(gold.text, k=30, mode="dense").hits
    other = [h.chunk for h in hits if h.chunk.company != gold.company]
    same = [c for c in other if c.policy_type == gold.policy_type]
    return (same or other or [None])[0]


def balanced_take(rows: list[dict], n: int) -> list[dict]:
    """Take n rows, as even as possible over the Yes / No / Conditional targets (other targets are taken in order)."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["target"]].append(r)
    if len(groups) <= 1:
        return rows[:n]
    out: list[dict] = []
    while len(out) < n and any(groups.values()):
        for key in sorted(groups):
            if groups[key] and len(out) < n:
                out.append(groups[key].pop(0))
    return out


def stratified_split(rows: list[dict], val_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    train, val = [], []
    for cat in sorted(by_cat):
        items = by_cat[cat][:]
        rng.shuffle(items)
        n_val = max(1, round(len(items) * val_fraction)) if len(items) >= 5 else 0
        val += items[:n_val]
        train += items[n_val:]
    return train, val


CTX_JOIN, CHR_NL = chr(10) * 2, chr(10)  # blank line between excerpts, newline after an excerpt id


# ------------------------------------------------------------------------------------------------ teacher stub (smoke / tests)
class _Resp:
    def __init__(self, text: str):
        self.text, self.cached = text, False


class StubLLM:
    """Deterministic stand-in for the teacher and the judge so the whole pipeline runs on CPU without any API call."""

    model = "stub-llm"

    def complete(self, prompt: str, system: str | None = None, json_mode: bool = False, temperature: float | None = None) -> _Resp:
        if "Write 8 diverse everyday questions" in prompt or "diverse everyday questions" in prompt:
            return _Resp(json.dumps({"questions": [f"How do I make a good soup number {i}?" for i in range(30)]}))
        if "Split the answer into its individual factual claims" in prompt:
            return _Resp(json.dumps({"claims": [{"claim": "x", "supported": True}]}))
        if "Do the excerpts contain enough information" in prompt:
            return _Resp(json.dumps({"answerable": False}))
        m = re.search(r"closely related to this topic.*?about (\S+)", prompt)
        company = re.search(r"Policy excerpt from (.+?) \(", prompt)
        if company:  # unanswered-question prompt
            return _Resp(json.dumps({"feasible": True, "question": f"Does {company.group(1)} offer free gift wrapping on orders?"}))
        ids = re.findall(r"^\[([a-z0-9-]+_Chunk\d+)\]", prompt, re.M)
        co = re.search(r"names (.+?)\. ", prompt)
        value = re.search(r'"eligibility": "(\w+)"', prompt)
        company_name = re.search(r"\(([^|]+) \|", prompt)
        company_name = company_name.group(1) if company_name else "Acme"
        target = value.group(1) if value else "Yes"
        a = ids[0]
        cites = ids[:2] if "both excerpts" in prompt else ids[:1]
        txt = " ".join(f"[{i}]" for i in cites)
        return _Resp(json.dumps({"feasible": True, "question": f"I bought something from {company_name} and want to know about this policy, what applies to me?",
                                 "eligibility": target, "answer": f"Per the policy {txt}.", "conditions": [f"A stated condition [{a}]"],
                                 "exceptions": [f"A stated exception [{cites[-1]}]"] if "exceptions" in prompt and "must not be empty" in prompt else [],
                                 "citations": cites}))


class MemoClient:
    """Model-agnostic memo in front of the teacher client.

    The generation loop is deterministic, so a re-run asks the same prompts in the same order. The LLM client's own cache is keyed
    by model, which would make a run with a SECOND model (another quota) start over. This memo is keyed by the prompt alone, so
    whichever model answered first, later runs replay those answers for free and only call the model for prompts not yet answered.
    `last_model` is the model behind the most recent answer (stored with it), so every example records its real teacher.
    Repeated call failures (a quota or rate limit that backoff cannot fix) stop the run cleanly instead of crashing it."""

    def __init__(self, client, path: Path, probe_models: list[str] | None = None):
        import hashlib

        self.client, self.path, self._hash = client, path, hashlib.sha256
        self.probe_models = probe_models or []  # other models whose cached answers may be reused
        self.memo: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.memo[r["key"]] = r
        self.last_model = client.model
        self.model = client.model

    def complete(self, prompt: str, system: str | None = None, json_mode: bool = False, temperature: float | None = None):
        key = self._hash(prompt.encode("utf-8")).hexdigest()
        if key in self.memo:
            self.last_model = self.memo[key]["model"]
            return _Resp(self.memo[key]["text"])
        hit = self._probe(prompt, system, json_mode, temperature)
        if hit is not None:
            self.memo[key] = {"key": key, "text": hit[1], "model": hit[0]}
            self._append(self.memo[key])
            self.last_model = hit[0]
            return _Resp(hit[1])
        try:
            resp = self.client.complete(prompt, system, json_mode=json_mode, temperature=temperature)
        except QuotaExhausted:
            raise
        except RuntimeError as e:  # retries exhausted on 429 / 5xx
            raise QuotaExhausted(f"teacher kept failing: {e}") from e
        self.memo[key] = {"key": key, "text": resp.text, "model": self.client.model}
        self._append(self.memo[key])
        self.last_model = self.client.model
        return resp

    def _append(self, rec: dict) -> None:
        import os

        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())  # Drive is a network mount: push the line out now, not when the session ends

    def _probe(self, prompt: str, system, json_mode: bool, temperature):
        """An answer another model already gave, read from the LLM client's own disk cache (free). Returns (model, text) or None."""
        if not self.probe_models:
            return None
        temp = self.client.default_temperature if temperature is None else temperature
        own = self.client.model
        try:
            for m in self.probe_models:
                self.client.model = m
                k = self.client._key(prompt, system, json_mode, temp)
                if k in self.client._cache:
                    return m, self.client._cache[k]
        finally:
            self.client.model = own
        return None


# ------------------------------------------------------------------------------------------------ stage 1: generate
def _held_out_sections() -> set[str]:
    from phase2_rag.benchmark.draft import OUT

    sids: set[str] = set()
    for split in ("test", "dev"):
        for line in (OUT / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                sids.update(json.loads(line)["gold_section_ids"] + [json.loads(line).get("trap_section_id", "")])
    sids.discard("")
    return sids


def _source_pool(chunks: list[Chunk], held_out: set[str]) -> list[dict]:
    out = []
    for c in chunks:
        n = len(c.text.split())
        if 60 <= n <= 330 and not SKIP_PATH.search(c.section_path) and not (set(c.section_ids) & held_out):
            out.append(asdict(c))
    return out


def plan_counts(cfg: dict) -> dict[str, tuple[int, int]]:
    """category -> (examples wanted in the final dataset, generation attempts allowed)."""
    d = cfg["dataset"]
    return {c: (n := round(d["target_total"] * d["mix"][c]), math.ceil(n * d["oversample"])) for c in CATEGORIES}


def _ctx(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{c['chunk_id']}] ({c['company']} | {c['policy_type']} | {c['section_path']})\n{c['text']}" for c in chunks)


def _ask(client, prompt: str) -> dict | None:
    try:
        resp = client.complete(prompt, TEACHER_SYSTEM, json_mode=True, temperature=0.4)
        obj = json.loads(resp.text)
    except (ValueError, KeyError):
        return None
    return obj if isinstance(obj, dict) else None


def generate(client, chunks: list[Chunk], cfg: dict, smoke: bool = False) -> tuple[list[dict], bool]:
    """Returns (records, complete). `complete` is False when the teacher quota stopped the run (re-run later; cached calls are free)."""
    d = cfg["dataset"]
    held = _held_out_sections() if not smoke else set()
    pool = _source_pool(chunks, held)
    by_id = {c.chunk_id: asdict(c) for c in chunks}
    log.info("source pool: %d chunks (benchmark gold sections held out: %d)", len(pool), len(held))
    rng = random.Random(d["seed"])
    used_docs: Counter = Counter()
    records: list[dict] = []
    values = ["Yes", "No", "Conditional"]
    try:
        for cat, (_, attempts) in plan_counts(cfg).items():
            if cat == "insufficient":
                n_off = round(attempts * d["insufficient_off_topic"])
                records += _gen_unanswered(client, pool, attempts - n_off, rng, used_docs, d["max_per_doc"])
                records += _gen_offtopic(client, n_off, rng)
                continue
            if cat == "informational":
                src = [c for c in pool if c["policy_type"] in ("privacy", "tos")]
            else:
                src = [c for c in pool if c["policy_type"] in ELIG_TYPES and RULE_CUE.search(c["text"])]
                if cat == "multi_exception":
                    src = [c for c in src if EXC_CUE.search(c["text"])]
                if cat == "hard_negative":
                    src = [c for c in src if c["policy_type"] in ("returns", "refund", "warranty")]
            cands = spread(src, attempts * 4, rng, used_docs, d["max_per_doc"])
            got, tried = 0, 0
            while cands and got < attempts:
                s = cands.pop(0)
                gold = [s]
                if cat == "multi_exception":
                    comp = _companion(s, by_id, held)
                    if not comp:
                        continue
                    gold = [s, comp]
                target = "NotApplicable" if cat == "informational" else values[tried % 3]
                tried += 1
                task = TASK_TEXT[cat].format(target=target, meaning=MEANING.get(target, ""), company=s["company"])
                prompt = ANSWER_PROMPT.format(context=_ctx(gold), task=task, company=s["company"], example_id=gold[0]["chunk_id"], value=target)
                obj = _ask(client, prompt)
                rec = {"category": cat, "target": target, "company": s["company"], "doc_id": s["doc_id"], "gold_chunk_ids": [g["chunk_id"] for g in gold],
                       "teacher": obj, "teacher_model": getattr(client, "last_model", client.model)}
                if obj and obj.get("feasible"):
                    got += 1
                    records.append(rec)
                else:
                    records.append({**rec, "teacher": {"feasible": False}})  # kept so the drop rate is visible
            log.info("%-15s %d feasible of %d attempts wanted", cat, got, attempts)
    except QuotaExhausted as e:
        log.warning("teacher quota reached: %s", e)
        return records, False
    return records, True


def _companion(s: dict, by_id: dict, held: set[str]) -> dict | None:
    """The next chunk of the same document (policy rules and their exceptions are usually neighbours)."""
    m = re.match(r"^(.*)_Chunk(\d+)$", s["chunk_id"])
    for delta in (1, -1):
        c = by_id.get(f"{m.group(1)}_Chunk{int(m.group(2)) + delta}")
        if c and 40 <= len(c["text"].split()) <= 330 and not (set(c["section_ids"]) & held):
            return c
    return None


def _gen_unanswered(client, pool, n, rng, used_docs, max_per_doc) -> list[dict]:
    out = []
    for s in spread(pool, n, rng, used_docs, max_per_doc):
        obj = _ask(client, UNANSWERED_PROMPT.format(company=s["company"], ptype=s["policy_type"], path=s["section_path"], text=s["text"]))
        out.append({"category": "insufficient", "subtype": "in_domain", "target": "InsufficientEvidence", "company": s["company"], "doc_id": s["doc_id"],
                    "gold_chunk_ids": [s["chunk_id"]], "teacher": obj if obj and obj.get("feasible") else {"feasible": False}, "teacher_model": getattr(client, "last_model", client.model)})
    return out


def _gen_offtopic(client, n, rng) -> list[dict]:
    qs: list[str] = []
    for theme in OFFTOPIC_THEMES:
        if len(qs) >= n:
            break
        obj = _ask(client, OFFTOPIC_PROMPT.format(n=12, theme=theme))
        qs += [q for q in (obj or {}).get("questions", []) if isinstance(q, str)]
    rng.shuffle(qs)
    return [{"category": "insufficient", "subtype": "off_topic", "target": "InsufficientEvidence", "company": "", "doc_id": "", "gold_chunk_ids": [],
             "teacher": {"feasible": True, "question": q}, "teacher_model": getattr(client, "last_model", client.model)} for q in qs[:n]]


# ------------------------------------------------------------------------------------------------ stage 2: assemble
def _token_counter(smoke: bool, model_id: str):
    if smoke:
        return lambda text: int(len(text.split()) * 1.6)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    return lambda text: len(tok(text, add_special_tokens=False)["input_ids"])


def _judge_json(judge, prompt: str) -> dict | None:
    try:
        obj = json.loads(judge.complete(prompt, JUDGE_SYSTEM, json_mode=True).text)
    except (ValueError, KeyError):
        return None
    return obj if isinstance(obj, dict) else None


class NLIJudge:
    """Quota-free validator for `assemble`: a local NLI cross-encoder checks every claim against the excerpts it cites (phase2_rag.verify_claims).
    Drop-in for the LLM judge. It cannot do the in-domain "do the excerpts answer this question" check, which needs a language model, so that
    check is skipped (and recorded as not judged) when this validator is used."""

    def __init__(self, verifier, llm=None):
        self.verifier, self.model = verifier, getattr(verifier, "model_name", "nli")
        self.llm = llm  # optional language model used ONLY for the in-domain "do the excerpts answer this question" check (about 70 calls)

    def supported_fraction(self, gold_chunks: list[Chunk], target: dict) -> float | None:
        from phase2_rag.verify_claims import verify_answer

        texts = {c.chunk_id: c.text for c in gold_chunks}
        # Conditions and exceptions restate the policy and are checked strictly. The free-form answer sentence mixes the policy with the user's
        # scenario ("If you win the dispute, ..."), which an NLI model scores as neutral even when it is right, so it is checked only when
        # there is nothing else to check (informational answers with empty condition lists). The hand-verified validation split covers the rest.
        res = verify_answer(self.verifier, {**target, "answer": ""}, texts)
        if res["n_claims"] == 0:
            res = verify_answer(self.verifier, target, texts)
        return res["supported_frac"]


def supported_fraction(judge, gold_chunks: list[Chunk], target: dict) -> float | None:
    if isinstance(judge, NLIJudge):
        return judge.supported_fraction(gold_chunks, target)
    context = "\n\n".join(f"[{c.chunk_id}]\n{c.text}" for c in gold_chunks)
    text = " ".join([target["answer"]] + target["conditions"] + target["exceptions"])
    obj = _judge_json(judge, FAITHFULNESS_JUDGE.format(context=context, answer=text))
    claims = (obj or {}).get("claims")
    if not claims:
        return None
    return sum(bool(c.get("supported")) for c in claims) / len(claims)


def assemble(records: list[dict], chunks: list[Chunk], retriever, judge, cfg: dict, smoke: bool = False) -> tuple[list[dict], dict]:
    d = cfg["dataset"]
    rng = random.Random(d["seed"] + 1)
    by_id = {c.chunk_id: c for c in chunks}
    count_tokens = _token_counter(smoke, cfg["training"]["model_id"])
    drops: Counter = Counter()
    repaired = 0

    bench = _benchmark_questions()
    bench_vecs = retriever.embedder.encode(bench, is_query=True) if bench else np.zeros((0, 1))
    kept_by_cat: dict[str, list[dict]] = defaultdict(list)
    kept_vecs: list[np.ndarray] = []
    wanted = {c: n for c, (n, _) in plan_counts(cfg).items()}

    for rec in records:
        cat, obj = rec["category"], rec["teacher"] or {}
        if len(kept_by_cat[cat]) >= wanted[cat] + 5:  # a small surplus; the exact trim happens below
            continue
        if not obj.get("feasible"):
            drops[f"{cat}:teacher_infeasible"] += 1
            continue
        gold = [by_id[i] for i in rec["gold_chunk_ids"] if i in by_id]
        if len(gold) != len(rec["gold_chunk_ids"]):
            drops[f"{cat}:gold_chunk_missing"] += 1  # the chunk file changed since generation
            continue

        if cat == "insufficient":
            question = str(obj.get("question", "")).strip()
            if not 15 <= len(question) <= 500:
                drops[f"{cat}:bad_question_length"] += 1
                continue
            target, extra = fallback(), []
        else:
            target, reason, rep = validate_target(obj, cat, rec["target"], rec["gold_chunk_ids"], rec["company"], str(obj.get("question", "")))
            if target is None:
                drops[f"{cat}:{reason}"] += 1
                continue
            repaired += rep
            question = target.pop("question")
            extra = []
            if cat == "hard_negative":
                nm = near_miss(gold[0], chunks, retriever)
                if nm is None:
                    drops[f"{cat}:no_near_miss"] += 1
                    continue
                extra = [nm]

        hits = retriever.search(question, k=d["k"] + 6, mode=d["mode"]).hits
        if cat == "insufficient":
            context = [h.chunk for h in hits[: d["k"]]]
            rng.shuffle(context)
        else:
            context = build_context(hits, gold, d["k"], extra, rng)
            if context is None:
                drops[f"{cat}:gold_does_not_fit_k"] += 1
                continue

        msgs = build_messages(question, context) + [{"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}]
        if count_tokens(" ".join(m["content"] for m in msgs)) + 30 > d["max_seq_len"]:
            drops[f"{cat}:too_long"] += 1
            continue

        vec = retriever.embedder.encode([question], is_query=True)[0]
        if len(bench_vecs) and float((bench_vecs @ vec).max()) > d["leakage_cosine"]:
            drops[f"{cat}:benchmark_leakage"] += 1
            continue
        if kept_vecs and float((np.stack(kept_vecs) @ vec).max()) > d["dedup_cosine"]:
            drops[f"{cat}:near_duplicate"] += 1
            continue

        supported = None
        if judge is not None:
            if cat == "insufficient" and isinstance(judge, NLIJudge):
                if judge.llm is not None and rec.get("subtype") == "in_domain":  # without a language model this check cannot be done and is skipped
                    obj2 = _judge_json(judge.llm, COVERS_PROMPT.format(context=CTX_JOIN.join(f"[{c.chunk_id}]" + CHR_NL + c.text for c in context), question=question))
                    if obj2 is None or obj2.get("answerable") is not False:
                        drops[f"{cat}:excerpts_answer_it"] += 1
                        continue
            elif cat == "insufficient" and rec.get("subtype") == "in_domain":
                obj2 = _judge_json(judge, COVERS_PROMPT.format(context="\n\n".join(f"[{c.chunk_id}]\n{c.text}" for c in context), question=question))
                if obj2 is None or obj2.get("answerable") is not False:
                    drops[f"{cat}:excerpts_answer_it"] += 1
                    continue
            elif cat != "insufficient":
                supported = supported_fraction(judge, gold, target)
                if supported is None or supported < d["min_supported"]:
                    drops[f"{cat}:unsupported_claims"] += 1
                    continue

        kept_vecs.append(vec)
        kept_by_cat[cat].append({
            "category": cat, "subtype": rec.get("subtype"), "target": rec["target"], "question": question, "company": rec["company"],
            "gold_chunk_ids": rec["gold_chunk_ids"], "gold_section_ids": sorted({c.section_id for c in gold}) if gold else [],
            "context_chunk_ids": [c.chunk_id for c in context], "messages": msgs, "target_json": target,
            "teacher_model": rec["teacher_model"], "judge_supported": supported, "judged": judge is not None,
        })

    final: list[dict] = []
    for cat in CATEGORIES:
        rows = balanced_take(kept_by_cat[cat], wanted[cat]) if cat in ("eligibility", "multi_exception", "hard_negative") else kept_by_cat[cat][: wanted[cat]]
        final += rows
        if len(rows) < wanted[cat]:
            log.warning("%s: only %d of %d wanted examples survived validation", cat, len(rows), wanted[cat])
    for i, r in enumerate(final, start=1):
        r["id"] = f"p3-{i:04d}"
    stats = {"wanted": wanted, "kept_per_category": dict(Counter(r["category"] for r in final)),
             "eligibility_balance": dict(Counter(r["target"] for r in final if r["category"] == "eligibility")),
             "verdict_distribution": dict(Counter(r["target_json"]["eligibility"] for r in final)),
             "drops": dict(sorted(drops.items())), "citations_repaired": repaired, "n_final": len(final),
             "judge_used": judge is not None, "n_generation_records": len(records)}
    return final, stats


def _benchmark_questions() -> list[str]:
    from phase2_rag.benchmark.draft import OUT

    qs = []
    for split in ("test", "dev"):
        for line in (OUT / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                qs.append(json.loads(line)["question"])
    return qs


# ------------------------------------------------------------------------------------------------ review file
REVIEW_HEADER = ["id", "category", "question", "context_chunk_ids", "gold_chunk_ids", "eligibility", "answer", "conditions", "exceptions", "citations",
                 "gold_chunk_text", "context_preview", "verified(yes/no)", "fixed_eligibility", "fixed_answer", "fixed_conditions", "fixed_exceptions", "notes"]


def write_review(val: list[dict], by_id: dict[str, Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(REVIEW_HEADER)
        for r in val:
            t = r["target_json"]
            gold = " || ".join(by_id[i].text[:1200] for i in r["gold_chunk_ids"] if i in by_id)
            preview = " || ".join(f"[{i}] " + by_id[i].text[:300] for i in r["context_chunk_ids"] if i in by_id) if r["category"] == "insufficient" else ""
            w.writerow([r["id"], r["category"], r["question"], ";".join(r["context_chunk_ids"]), ";".join(r["gold_chunk_ids"]), t["eligibility"], t["answer"],
                        " | ".join(t["conditions"]), " | ".join(t["exceptions"]), ";".join(t["citations"]), gold, preview, "", "", "", "", "", ""])


def apply_review(csv_path: Path, val_path: Path, out_path: Path) -> dict:
    """Keep only the rows the author verified. 'yes' keeps as is; 'no' with fixed_eligibility / fixed_answer applies the fix and keeps
    the row; 'no' without a fix drops it. Output rows carry verified=true."""
    rows = {r["id"]: r for r in csv.DictReader(csv_path.open(encoding="utf-8"))}
    val = [json.loads(x) for x in val_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    kept, dropped, fixed = [], [], 0
    for r in val:
        row = rows.get(r["id"])
        verdict = (row or {}).get("verified(yes/no)", "").strip().lower()
        if verdict == "yes":
            kept.append({**r, "verified": True})
        elif verdict == "no" and any((row.get(c) or "").strip() for c in ("fixed_eligibility", "fixed_answer", "fixed_conditions", "fixed_exceptions")):
            t = dict(r["target_json"])
            fe, fa = (row.get("fixed_eligibility") or "").strip(), (row.get("fixed_answer") or "").strip()
            if fe:
                if fe not in ELIGIBILITY:
                    raise SystemExit(f"{r['id']}: fixed_eligibility {fe!r} is not one of {ELIGIBILITY}")
                t["eligibility"] = fe
            if fa:
                t["answer"] = fa
            for col, key in (("fixed_conditions", "conditions"), ("fixed_exceptions", "exceptions")):
                v = (row.get(col) or "").strip()
                if v:  # "-" empties the list; otherwise items separated by " | "
                    t[key] = [] if v == "-" else [x.strip() for x in v.split(" | ") if x.strip()]
            msgs = r["messages"][:-1] + [{"role": "assistant", "content": json.dumps(t, ensure_ascii=False)}]
            kept.append({**r, "target_json": t, "messages": msgs, "verified": True, "corrected": True})
            fixed += 1
        else:
            dropped.append(r["id"])
    out_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in kept) + "\n", encoding="utf-8")
    return {"kept": len(kept), "corrected": fixed, "dropped": dropped}


# ------------------------------------------------------------------------------------------------ CLI
def _load_chunks(cfg: dict, smoke: bool) -> list[Chunk]:
    base = subdir("phase2")
    return load_chunks(base / ("smoke_chunks" if smoke else "chunks") / f"{cfg['dataset']['strategy']}.jsonl")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def _cmd_generate(args) -> int:
    from common.llm_client import LLMClient

    cfg = load_cfg()
    client = StubLLM() if args.smoke else MemoClient(LLMClient(args.role, model=args.model), phase3_dir(False) / "teacher_memo.jsonl",
                                                     probe_models=["openai/gpt-oss-120b", "openai/gpt-oss-20b"])
    if args.smoke:
        cfg["dataset"].update(target_total=20, max_per_doc=10)
    chunks = _load_chunks(cfg, args.smoke)
    records, complete = generate(client, chunks, cfg, args.smoke)
    out = phase3_dir(args.smoke) / "generated.jsonl"
    if out.exists() and not complete:  # a stopped re-run must never replace more work with less
        have = sum(1 for line in out.open(encoding="utf-8") if line.strip())
        if have > len(records):
            log.warning("generated.jsonl already holds %d records (this run reached %d): keeping it", have, len(records))
            return 2
    _write_jsonl(out, records)
    log.info("wrote %d generation records -> %s (complete=%s, last teacher=%s, memo entries=%d)", len(records), out, complete, client.model, len(getattr(client, "memo", {})))
    if not complete:
        log.warning("Stopped early on the teacher's daily quota. Re-run the same command later (cached calls are free), or use --model with another model.")
        return 2
    return 0


def _cmd_assemble(args) -> int:
    from common.llm_client import LLMClient
    from phase2_rag.index import HashEmbedder
    from phase2_rag.retrieve import Retriever

    cfg = load_cfg()
    if args.smoke:
        cfg["dataset"].update(target_total=20, max_per_doc=10, leakage_cosine=0.999)
    p3 = phase3_dir(args.smoke)
    records = [json.loads(x) for x in (p3 / "generated.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    chunks = _load_chunks(cfg, args.smoke)
    strategy = cfg["dataset"]["strategy"]
    retriever = Retriever.load(strategy, embedder=HashEmbedder(), smoke=True) if args.smoke else Retriever.load(strategy)
    if args.no_judge:
        judge = None
    elif args.nli:
        from phase2_rag.verify_claims import NLIVerifier

        class _StubNLI:
            model_name, threshold = "stub-nli", 0.5

            def entail_probs(self, pairs):
                return [0.9] * len(pairs)

        covers = None
        if args.smoke:
            covers = StubLLM() if args.covers_model else None
        elif args.covers_model:
            covers = LLMClient(args.covers_role, model=args.covers_model)
        judge = NLIJudge(_StubNLI() if args.smoke else NLIVerifier(), llm=covers)
    else:
        judge = StubLLM() if args.smoke else LLMClient("judge", model=args.judge_model)
    try:
        final, stats = assemble(records, chunks, retriever, judge, cfg, args.smoke)
    except QuotaExhausted as e:
        log.warning("judge quota reached: %s. Re-run (cached judge calls are free) or pass --judge-model.", e)
        return 2
    train, val = stratified_split(final, cfg["dataset"]["val_fraction"], cfg["dataset"]["seed"])
    ds = subdir("smoke", "phase3", "dataset") if args.smoke else subdir("phase3", "dataset")
    _write_jsonl(ds / "train.jsonl", train)
    _write_jsonl(ds / "val_unverified.jsonl", val)
    write_review(val, {c.chunk_id: c for c in chunks}, (ds / "val_review.csv") if args.smoke else REVIEW_CSV)
    stats.update(n_train=len(train), n_val=len(val), judge_model=getattr(judge, "model", None), teacher_models=sorted({r["teacher_model"] for r in final}))
    out = ds if args.smoke else results_dir("phase3")
    save_json_with_config(out / "dataset_stats.json", stats, {"dataset": cfg["dataset"]})
    log.info("dataset: %d train + %d val (val needs hand verification). per category %s, verdicts %s", len(train), len(val),
             stats["kept_per_category"], stats["verdict_distribution"])
    log.info("drops: %s", stats["drops"])
    return 0


def _cmd_apply(args) -> int:
    ds = subdir("smoke", "phase3", "dataset") if args.smoke else subdir("phase3", "dataset")
    res = apply_review(Path(args.csv), ds / "val_unverified.jsonl", ds / "val.jsonl")
    log.info("val.jsonl written: %s", res)
    return 0


def _cmd_status(args) -> int:
    """What survived on Drive: the generation memo, the Groq call cache, the generated file."""
    import collections
    import time

    p3 = phase3_dir(False)
    for name, path in (("teacher memo", p3 / "teacher_memo.jsonl"), ("groq call cache", subdir("llm_cache") / "groq.jsonl")):
        if not path.exists():
            print(f"{name}: missing ({path})")
            continue
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        print(f"{name}: {len(rows)} entries {dict(collections.Counter(r.get('model') for r in rows))}, modified {time.ctime(path.stat().st_mtime)}")
    g = p3 / "generated.jsonl"
    if g.exists():
        rows = [json.loads(x) for x in g.read_text(encoding="utf-8").splitlines() if x.strip()]
        print(f"generated.jsonl: {len(rows)} records {dict(collections.Counter(r['category'] for r in rows))}, "
              f"feasible {sum(bool((r.get('teacher') or {}).get('feasible')) for r in rows)}, "
              f"teachers {dict(collections.Counter(r['teacher_model'] for r in rows))}")
    return 0


def _cmd_inspect_nli(args) -> int:
    """Print a sample of teacher claims with their NLI score and the best-matching window of the cited chunk, to calibrate the validator by eye
    and to see the score distribution over all claims."""
    from phase2_rag.verify_claims import NLIVerifier, premise_windows, verify_answer

    cfg = load_cfg()
    chunks = {c.chunk_id: c for c in _load_chunks(cfg, False)}
    recs = [json.loads(x) for x in (phase3_dir(False) / "generated.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    rng = random.Random(args.seed)
    pool = [r for r in recs if r["category"] in ("eligibility", "informational") and (r["teacher"] or {}).get("feasible")]
    rng.shuffle(pool)
    ver = NLIVerifier()
    all_p: list[float] = []
    shown = 0
    for r in pool[: args.n]:
        t = {k: (r["teacher"] or {}).get(k) or ([] if k != "answer" and k != "eligibility" else "") for k in ("eligibility", "answer", "conditions", "exceptions", "citations")}
        res = verify_answer(ver, t, {i: chunks[i].text for i in r["gold_chunk_ids"] if i in chunks})
        for c in res["claims"]:
            if c["p_entail"] is not None:
                all_p.append(c["p_entail"])
        if shown < args.show:
            shown += 1
            print(f"--- {r['category']} {r['company']} | supported_frac={res['supported_frac']}")
            for c in res["claims"]:
                best = ""
                if c["cited"] and c["cited"][0] in chunks:
                    wins = premise_windows(chunks[c["cited"][0]].text)
                    probs = ver.entail_probs([(w, c["claim"]) for w in wins])
                    best = wins[max(range(len(wins)), key=lambda i: probs[i])][:260]
                print(f"  p={c['p_entail']}  [{c['source']}] {c['claim'][:170]}\n      best window: {best}")
    if all_p:
        all_p.sort()
        q = lambda f: round(all_p[int(f * (len(all_p) - 1))], 3)
        print(f"claims scored: {len(all_p)}; p quantiles 10/25/50/75/90%: {q(.1)} {q(.25)} {q(.5)} {q(.75)} {q(.9)}; share >=0.5: {sum(x >= 0.5 for x in all_p) / len(all_p):.2f}; >=0.3: {sum(x >= 0.3 for x in all_p) / len(all_p):.2f}; >=0.1: {sum(x >= 0.1 for x in all_p) / len(all_p):.2f}")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    i = sub.add_parser("inspect-nli")
    i.add_argument("--n", type=int, default=150, help="how many generated examples to score")
    i.add_argument("--show", type=int, default=6, help="how many of them to print in full")
    i.add_argument("--seed", type=int, default=0)
    g = sub.add_parser("generate")
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--model", default=None, help="override the teacher model id (a model with quota left)")
    g.add_argument("--role", default="teacher", choices=["teacher", "judge"], help="LLM role to use as the generator (default: Groq teacher)")
    a = sub.add_parser("assemble")
    a.add_argument("--smoke", action="store_true")
    a.add_argument("--no-judge", action="store_true")
    a.add_argument("--covers-model", default=None, help="with --nli: LLM model id for the in-domain 'excerpts answer it' check of insufficient-evidence examples")
    a.add_argument("--covers-role", default="judge", choices=["judge", "teacher"])
    a.add_argument("--nli", action="store_true", help="validate claims with the local NLI cross-encoder instead of an LLM judge (no API quota)")
    a.add_argument("--judge-model", default=None)
    r = sub.add_parser("apply-review")
    r.add_argument("--csv", required=True)
    r.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    sys.exit({"generate": _cmd_generate, "assemble": _cmd_assemble, "apply-review": _cmd_apply, "status": _cmd_status, "inspect-nli": _cmd_inspect_nli}[args.cmd](args))


if __name__ == "__main__":
    main()
