"""Qualitative input -> output sanity checks written to markdown (>= 3 per model variant).

Probes are hand-written, realistic clauses (not drawn from any training split) so the output shows
how each model behaves on unseen text. Outputs are whatever the model produces; nothing is edited.
"""
from __future__ import annotations

import torch

from phase1_transformers.data import LABELS
from phase1_transformers.models import DecoderLM, EncoderClassifier, Seq2Seq
from phase1_transformers.tokenizer import BPETokenizer

CLS_PROBES = [
    "Items may be returned within 30 days of delivery for a full refund to the original payment method.",
    "We share your browsing history and device identifiers with advertising partners.",
    "The manufacturer warrants this product against defects in materials for one year from purchase.",
    "In no event shall the company be liable for any indirect or consequential damages.",
    "These terms are governed by the laws of the State of California.",
]
LM_PROMPTS = ["Items may be returned", "We collect your", "The warranty does not cover", "We shall not be liable"]
S2S_PROBES = [
    "The Company shall not be liable for any indirect, incidental or consequential damages arising out of the use of the Service.",
    "Returns are accepted within thirty (30) days of delivery, provided that the item is unused and in its original packaging.",
    "The Licensee may terminate this Agreement at any time upon written notice to the Licensor.",
]


@torch.no_grad()
def classification_sanity(model: EncoderClassifier, tok: BPETokenizer, device, extra: list[tuple[str, str]] = ()) -> str:
    model.eval()
    lines = ["# Encoder sanity checks (clause intent)", "", "| clause | predicted | confidence | gold |", "|---|---|---|---|"]
    for text, gold in [(t, "-") for t in CLS_PROBES] + list(extra):
        ids = torch.tensor([[tok.cls_id] + tok.encode(text)[: model.c.max_len - 1]], device=device)
        p = torch.softmax(model(ids)[0].float(), -1)
        k = int(p.argmax())
        lines.append(f"| {text[:110]} | {LABELS[k]} | {p[k]:.2f} | {gold} |")
    return "\n".join(lines) + "\n"


@torch.no_grad()
def lm_sanity(model: DecoderLM, tok: BPETokenizer, device, seed: int = 0) -> str:
    torch.manual_seed(seed)
    lines = ["# Decoder LM sanity checks (continuations)", ""]
    for p in LM_PROMPTS:
        prompt = [tok.bos_id] + tok.encode(p)
        for name, kw in [("greedy", dict(temperature=0.0)), ("T=0.8, top-k=40", dict(temperature=0.8, top_k=40))]:
            out = model.generate(prompt, max_new_tokens=40, eos_id=tok.eos_id, **kw)
            lines += [f"**Prompt:** {p}  ", f"**{name}:** {tok.decode(out)}", ""]
    return "\n".join(lines)


@torch.no_grad()
def seq2seq_sanity(model: Seq2Seq, tok: BPETokenizer, device, extra: list[tuple[str, str]] = (), no_repeat_ngram: int = 0) -> str:
    lines = ["# Seq2Seq sanity checks (legal clause -> plain English, greedy)", ""]
    for text, ref in [(t, None) for t in S2S_PROBES] + list(extra):
        src = torch.tensor([tok.encode(text)[: model.c.max_len]], device=device)
        out = tok.decode(model.greedy_decode(src, tok.bos_id, tok.eos_id, max_len=model.c.max_len, no_repeat_ngram=no_repeat_ngram)[0])
        lines += [f"**Clause:** {text}  ", f"**Model:** {out}  "] + ([f"**Reference:** {ref}  "] if ref else []) + [""]
    return "\n".join(lines)
