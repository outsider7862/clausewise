"""Claim-level citation verification with a local NLI cross-encoder (bonus feature, and the quota-free validator for the Phase 3 dataset).

An answer is split into claims: every sentence of the answer, and every condition and exception. A claim says which chunks it
cites with inline marks like [daraz-returns_Chunk4]. Each claim is then checked against the text of the chunk(s) it cites:

    premise     every window of two consecutive sentences of the cited chunk(s); the best-scoring window counts
    hypothesis  the claim with its [chunk id] marks removed
    supported   the NLI model's probability of "entailment" is at least `threshold`

A claim with no citation is checked against all the chunks the answer cites. The score is the share of supported claims.
This is independent of the LLM judge: no API, no quota, and a different model family from the generators.

The model is an NLI cross-encoder from Hugging Face (default `cross-encoder/nli-deberta-v3-base`). Its label order is read from
the model config (`id2label`) instead of being assumed.

Run (re-check a records file):  python -m phase2_rag.verify_claims --records results/phase3/r16_a32_peft_test.jsonl
Writes <records>_nli.json next to the records: the share of supported claims overall and per question.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from phase2_rag.schema import INLINE_CITATION

DEFAULT_MODEL = "cross-encoder/nli-deberta-v3-base"
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[(])")


def strip_citations(text: str) -> str:
    return re.sub(r"\s*\[[a-z0-9][a-z0-9-]*_Chunk\d+\]", "", text).strip(" ,;")


def split_claims(answer: dict) -> list[dict]:
    """Claims of a structured answer: [{"claim": text without citation marks, "cited": [chunk ids], "source": "answer"|"condition"|"exception"}].
    Items that are only a citation or are empty are dropped."""
    out = []
    for source, items in (("answer", SENTENCE_SPLIT.split(str(answer.get("answer", "")).strip())),
                          ("condition", answer.get("conditions", [])), ("exception", answer.get("exceptions", []))):
        for item in items:
            item = str(item).strip()
            claim = strip_citations(item)
            if len(claim.split()) >= 3:
                out.append({"claim": claim, "cited": list(dict.fromkeys(INLINE_CITATION.findall(item))), "source": source})
    return out


class NLIVerifier:
    """Entailment probabilities from an NLI cross-encoder (transformers, no extra dependency)."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None, batch_size: int = 16, max_length: int = 512, threshold: float = 0.5):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        labels = {int(i): str(l).lower() for i, l in self.model.config.id2label.items()}
        if "entailment" not in labels.values():
            raise ValueError(f"{model_name} has no 'entailment' label: {labels}")
        self.entail_index = next(i for i, l in labels.items() if l == "entailment")
        self.model_name, self.batch_size, self.max_length, self.threshold = model_name, batch_size, max_length, threshold

    def entail_probs(self, pairs: list[tuple[str, str]]) -> list[float]:
        """pairs are (premise, hypothesis)."""
        import torch

        out: list[float] = []
        for i in range(0, len(pairs), self.batch_size):
            chunk = pairs[i:i + self.batch_size]
            enc = self.tok([p for p, _ in chunk], [h for _, h in chunk], truncation="only_first", max_length=self.max_length, padding=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                probs = torch.softmax(self.model(**enc).logits.float(), dim=-1)[:, self.entail_index]
            out += [float(x) for x in probs]
        return out


def premise_windows(text: str, size: int = 2, max_chars: int = 1500) -> list[str]:
    """Windows of up to `size` consecutive sentences (stride 1). A claim usually paraphrases one or two sentences of a long policy chunk;
    an NLI model asked about the whole chunk is diluted by everything else in it. The claim is therefore scored against every window and the
    best score is kept. A short text comes back as a single window."""
    sents = [x.strip() for x in re.split(r"(?<=[.!?;:])\s+|\n+", text) if x.strip()]
    if len(sents) <= size:
        return [text.strip()[:max_chars]]
    return [" ".join(sents[i:i + size])[:max_chars] for i in range(len(sents) - size + 1)]


def verify_answer(verifier, answer: dict, chunk_text: dict[str, str], window: int = 2) -> dict:
    """Check every claim of `answer` against the chunks it cites. `chunk_text` maps chunk id -> text.
    Returns {"claims": [{claim, cited, source, p_entail, supported}], "supported_frac": float|None, "n_claims": int}."""
    claims = split_claims(answer)
    listed = [str(i) for i in answer.get("citations", []) if isinstance(i, str)]  # the answer's own citations list, for claims with no inline mark
    all_cited = list(dict.fromkeys([i for c in claims for i in c["cited"]] + listed))
    pairs, owner = [], []  # one pair per (claim, premise window); `owner` maps a pair back to its claim
    for k, c in enumerate(claims):
        ids = [i for i in (c["cited"] or all_cited) if i in chunk_text]
        for i in ids:
            for w in premise_windows(chunk_text[i], window):
                pairs.append((w, c["claim"]))
                owner.append(k)
    probs = verifier.entail_probs(pairs) if pairs else []
    for c in claims:
        c["p_entail"], c["supported"] = None, False  # a claim with no readable evidence counts as unsupported
    for k, p in zip(owner, probs):
        if claims[k]["p_entail"] is None or p > claims[k]["p_entail"]:
            claims[k]["p_entail"] = p  # the best window wins
    for c in claims:
        c["supported"] = c["p_entail"] is not None and c["p_entail"] >= verifier.threshold
    return {"claims": claims, "n_claims": len(claims), "supported_frac": (sum(c["supported"] for c in claims) / len(claims)) if claims else None}


def main() -> None:
    from common.logging import get_logger, save_json_with_config
    from phase2_rag.retrieve import Retriever

    log = get_logger("verify_claims")
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True, help="per-question records (evaluate generate / ablation output)")
    ap.add_argument("--strategy", default="structure")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()
    records = [json.loads(x) for x in Path(args.records).read_text(encoding="utf-8").splitlines() if x.strip()]
    retriever = Retriever.load(args.strategy)
    text = {c.chunk_id: c.text for c in retriever.chunks}
    verifier = NLIVerifier(args.model, threshold=args.threshold)
    per_q, supported, total = {}, 0, 0
    for r in records:
        obj = r.get("parsed")
        if r.get("gate_refused") or not isinstance(obj, dict) or obj.get("eligibility") == "InsufficientEvidence":
            continue
        v = verify_answer(verifier, obj, text)
        per_q[r["id"]] = v
        supported += sum(c["supported"] for c in v["claims"])
        total += v["n_claims"]
    summary = {"claims_checked": total, "claims_supported": supported, "support_rate": supported / total if total else None, "questions_checked": len(per_q)}
    out = Path(args.records).with_name(f"{Path(args.records).stem}_nli.json")  # next to the records it checks
    save_json_with_config(out, {"summary": summary, "per_question": per_q}, {"records": args.records, "nli_model": args.model, "threshold": args.threshold})
    log.info("%s -> %s", json.dumps(summary), out)


if __name__ == "__main__":
    main()
