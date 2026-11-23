"""Generation: load the LLM (base, or base + LoRA adapter), answer one question end to end.

`answer_question` is the whole RAG path for one query:
    retrieve -> tau gate (no LLM call if too weak) -> prompt -> greedy generation -> guardrail post-checks
and returns a flat record with everything evaluation needs (retrieved ids, raw output, parse/schema flags,
invented ids, latency, settings). The same function serves Phase 2 (base model) and Phase 3 (adapter on/off).

Base vs adapter without loading two models: load once with the adapter and use `with gen.base_only():` to run the
base model through the same weights (PEFT `disable_adapter`).
"""
from __future__ import annotations

import json
import time
from contextlib import contextmanager

from phase2_rag.guardrails import GuardResult, below_threshold, check_output, repair_prompt
from phase2_rag.prompts import build_messages
from phase2_rag.retrieve import Retrieval, Retriever
from phase2_rag.schema import fallback


class Generator:
    """Hugging Face causal LM, greedy decoding. fp16 on GPU (a T4 has no bf16), fp32 on CPU."""

    def __init__(self, model_id: str, adapter_path: str | None = None, device: str | None = None, max_new_tokens: int = 400):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(self.device)
        self.adapter = adapter_path
        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()
        self.model_id, self.max_new_tokens = model_id, max_new_tokens

    @contextmanager
    def base_only(self):
        """Run the base model with the adapter switched off (no-op when no adapter is loaded)."""
        if self.adapter:
            with self.model.disable_adapter():
                yield
        else:
            yield

    def generate(self, messages: list[dict]) -> str:
        import torch

        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tok(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False, pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


class StubGenerator:
    """Deterministic fake model for smoke runs and tests: cites the first chunk shown. Never produces a result."""

    model_id, adapter = "stub-generator", None

    @contextmanager
    def base_only(self):
        yield

    def generate(self, messages: list[dict]) -> str:
        import re

        ids = re.findall(r"^\[([a-z0-9-]+_Chunk\d+)\]", messages[-1]["content"], re.M)
        if not ids:
            return json.dumps(fallback())
        return json.dumps({"eligibility": "Conditional", "answer": f"See [{ids[0]}].", "conditions": [f"Stub condition [{ids[0]}]"],
                           "exceptions": [], "citations": [ids[0]]})


def answer_question(question: str, retriever: Retriever, generator, k: int = 4, mode: str = "hybrid", tau: float | None = None,
                    repair: bool = False, retrieval: Retrieval | None = None) -> dict:
    """One question through the full pipeline. `retrieval` may be passed in (cached) so base and adapter see identical context."""
    t0 = time.time()
    ret = retrieval or retriever.search(question, k=k, mode=mode)
    hits = ret.hits[:k]
    rec = {
        "question": question, "mode": mode, "k": k, "tau": tau, "max_dense_sim": ret.max_dense_sim,
        "retrieved": [{"chunk_id": h.chunk.chunk_id, "section_id": h.chunk.section_id, "section_ids": h.chunk.section_ids,
                       "rank": h.rank, "score": h.score, "dense_sim": h.dense_sim} for h in hits],
        "model": generator.model_id, "adapter": generator.adapter, "repaired": False,
    }
    if below_threshold(ret.max_dense_sim, tau):
        rec.update(gate_refused=True, raw_output="", parsed=None, parse_error="gated", schema_problems=[], valid_json=False,
                   schema_ok=False, cited=[], invented=[], final=fallback(), degraded=False)
        rec["latency_s"] = time.time() - t0
        return rec
    messages = build_messages(question, [h.chunk for h in hits])
    raw = generator.generate(messages)
    res: GuardResult = check_output(raw, [h.chunk.chunk_id for h in hits])
    if repair and not res.schema_ok:  # app mode only; evaluation never repairs
        raw2 = generator.generate(messages + [{"role": "assistant", "content": raw}, {"role": "user", "content": repair_prompt(res)}])
        res = check_output(raw2, [h.chunk.chunk_id for h in hits])
        rec["repaired"] = True
    rec.update(gate_refused=False, raw_output=res.raw, parsed=res.parsed, parse_error=res.parse_error, schema_problems=res.schema_problems,
               valid_json=res.valid_json, schema_ok=res.schema_ok, cited=res.cited, invented=res.invented, final=res.final,
               degraded=res.degraded)
    rec["latency_s"] = time.time() - t0
    return rec
